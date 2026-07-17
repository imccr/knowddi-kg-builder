import torch
import os
import csv
import numpy as np
import time
import logging
import random
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
import json
from sklearn import metrics
from utils.graph_utils import collate_dgl, move_batch_to_device_dgl


GLOBAL_SEED=1
GLOBAL_WORKER_ID=None

class Trainer(object):
    def __init__(self, params, model, train_data,valid_evaluator,test_evaluator):

        self.params = params
        self.graph_classifier = model

        self.train_data = train_data
        self.valid_evaluator = valid_evaluator
        self.test_evaluator = test_evaluator

        self.batch_size = params.batch_size
        self.collate_fn = collate_dgl
        self.num_workers = params.num_workers
        self.params = params
        self.updates_counter = 0
        self.early_stop = 0
        model_params = list(self.graph_classifier.parameters())
        logging.info('Total number of parameters: %d' % sum(map(lambda x: x.numel(), model_params)))

        self.optimizer = Adam(self.graph_classifier.parameters(), lr=params.lr, weight_decay=params.weight_decay_rate)
        self.scheduler = ExponentialLR(self.optimizer, params.lr_decay_rate)

        if params.dataset == 'drugbank':
            self.criterion = nn.CrossEntropyLoss()
        elif params.dataset == 'BioSNAP':
            self.criterion = nn.BCELoss(reduce=False)
        self.move_batch_to_device = move_batch_to_device_dgl
        self.reset_training_state()

        # --- metric history for the progress-report graphs ---
        self.history = []                       # one row per epoch
        self.latest_val_result = {}             # most recent validation metrics
        self.metrics_csv = os.path.join(self.params.exp_dir, 'metrics.csv')
        self.pred_npz = os.path.join(self.params.exp_dir, 'predictions.npz')
        

    def train_batch(self):
        total_loss = 0
        all_labels = []
        all_scores = []
        def init_fn(worker_id): 
            global GLOBAL_WORKER_ID
            GLOBAL_WORKER_ID = worker_id
            seed = GLOBAL_SEED + worker_id
            np.random.seed(seed)
            random.seed(seed)
            os.environ['PYTHONHASHSEED'] = str(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False

        train_dataloader = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=self.collate_fn, worker_init_fn=init_fn)
        self.graph_classifier.train()
        bar = tqdm(enumerate(train_dataloader))

        for b_idx, batch in bar:
            #polarity are whether these data are pos or neg 
            if self.params.dataset == 'drugbank':
                subgraph_data, relation_labels, polarity = self.move_batch_to_device(batch, self.params.device,multi_type=1)
            elif self.params.dataset == 'BioSNAP':
                subgraph_data, relation_labels, polarity = self.move_batch_to_device(batch, self.params.device,multi_type=2)
            self.optimizer.zero_grad()
            scores = self.graph_classifier(subgraph_data)

            if self.params.dataset == 'drugbank':
                loss = self.criterion(scores, relation_labels)
            elif self.params.dataset == 'BioSNAP':
                m = nn.Sigmoid()
                scores = m(scores)
                polarity = polarity.unsqueeze(1)
                loss_train = self.criterion(scores, relation_labels * polarity)
                loss = torch.sum(loss_train * relation_labels) 
            loss.backward()
            clip_grad_norm_(self.graph_classifier.parameters(), max_norm=10, norm_type=2)
            self.optimizer.step()
            self.updates_counter += 1
            bar.set_description('batch: ' + str(b_idx+1) + '/ loss_train: ' + str(loss.cpu().detach().numpy()))
            with torch.no_grad():
                total_loss += loss.item()
                if self.params.dataset != 'BioSNAP':
                    label_ids = relation_labels.to('cpu').numpy()
                    all_labels += label_ids.flatten().tolist()
                    all_scores += torch.argmax(scores, dim=1).cpu().flatten().tolist() 

            # valid and test
            if self.updates_counter % self.params.eval_every_iter == 0:
                tic = time.time()
                # result, save_dev_data = self.valid_evaluator.eval()
                result, save_dev_data = self.valid_evaluator.eval()

                logging.info('Eval Performance:' + str(result) + 'in ' + str(time.time() - tic)+'s')
                tic = time.time()
                # test_result, save_test_data = self.test_evaluator.eval()
                test_result, save_test_data = self.test_evaluator.eval()
                logging.info('Test Performance:' + str(test_result) + 'in ' + str(time.time() - tic)+'s')

                self.latest_val_result = result       # remember for the per-epoch CSV row

                if result['auc'] >= self.best_metric:
                    self.save_classifier()
                    self.early_stop = 0
                    self.best_metric = result['auc']
                    self.test_best_metric = test_result['auc']
                    self.not_improved_count = 1
                    # dump the best model's test predictions for confusion-matrix / ROC / per-class F1
                    if self.params.dataset != 'BioSNAP':
                        np.savez(self.pred_npz,
                                 labels=self.test_evaluator.last_labels,
                                 scores=self.test_evaluator.last_scores,
                                 probs=self.test_evaluator.last_probs)
                    if self.params.dataset != 'BioSNAP':
                        logging.info('Test Performance Per Class:' + str(save_test_data) + 'in ' + str(time.time() - tic)+'s')
                    else:
                        with open('experiments/%s/result.json'%(self.params.experiment_name), 'a') as f:
                            f.write(json.dumps(save_test_data))
                            f.write('\n')
                else:
                    self.not_improved_count += 1
                    if self.not_improved_count >= self.params.early_stop_epoch:
                        self.early_stop=1
                        break
                self.last_metric = result['auc']
                self.scheduler.step()

        if self.params.dataset != 'BioSNAP':
            auc = metrics.f1_score(all_labels, all_scores, average='macro')
            auc_pr = metrics.f1_score(all_labels, all_scores, average='micro')
            f1 = metrics.f1_score(all_labels, all_scores, average=None)
            return total_loss/b_idx, auc, auc_pr,f1
        else:
            return total_loss/b_idx,0,0,0

    def save_classifier(self):
        torch.save(self.graph_classifier, os.path.join(self.params.exp_dir, 'best_graph_classifier.pth'))
        logging.info('Better models found w.r.t accuracy. Saved it!')

    def reset_training_state(self):
        self.best_metric = 0
        self.test_best_metric = 0
        self.last_metric = 0
        self.not_improved_count = 1

    def _record_epoch(self, epoch, loss, train_macro_f1, train_micro_f1):
        """Append one row of metrics to self.history and rewrite metrics.csv."""
        v = self.latest_val_result
        row = {
            'epoch': epoch,
            'train_loss': loss,
            'train_macro_f1': train_macro_f1,
            'train_micro_f1': train_micro_f1,
            'val_macro_f1': v.get('auc', float('nan')),
            'val_micro_f1': v.get('auc_pr', float('nan')),
            'val_accuracy': v.get('acc', float('nan')),
            'val_kappa': v.get('k', float('nan')),
            'val_roc_auc': v.get('roc_auc', float('nan')),
            'val_pr_auc': v.get('pr_auc', float('nan')),
        }
        self.history.append(row)
        with open(self.metrics_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(self.history)

    def train(self):
        self.reset_training_state()
        for epoch in range(1, self.params.num_epochs + 1):
            time_start = time.time()
            loss, auc, auc_pr,f1 = self.train_batch()
            time_elapsed = time.time() - time_start
            logging.info(f'Epoch {epoch} with loss: {loss}, training auc: {auc}, training auc_pr: {auc_pr}, best validation AUC: {self.best_metric} in {time_elapsed}')
            self._record_epoch(epoch, loss, auc, auc_pr)
            # if self.early_stop==1 and epoch>=25:
            #     logging.info(f"Validation performance didn\'t improve for {self.params.early_stop_epoch} epochs. Training stops.")
            #     break
