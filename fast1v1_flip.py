#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
from sklearn import metrics
from IPython import embed
import scipy.io as scio
import torch.nn as nn

class Faster1v1_flip(object):
    ''' Speed up the module of the face verification during the training '''

    def __init__(self, backbone, testdata):

        # self.args   = args
        self.model  = backbone
        self.data   = testdata
        self.device = torch.cuda.is_available()


    def _model_loader(self):
        pass


    def _data_loader(self):
        pass

    def _quickly_1v1(self, loader = 'lfw_112'):
        # s_path = '/home/pris/yuying/2021/dul-pytorch-master/mat1/'
        self.model.eval()
        with torch.no_grad():
            simi_list   = []
            simi_save = None
            for idx, (imgs, pair_info) in enumerate(self.data[loader]):
                # if idx % 100 == 0:
                #     print(idx)
                # print(idx)
                # print('pair_info:', pair_info.shape)     # (64, 3) [['jpg','jpg','0']]
                imgs = imgs.view((-1, 3, imgs.size(-2), imgs.size(-1)))
                # imgs = imgs.view((-1, 1, imgs.size(-2), imgs.size(-1)))
                # imgs_f = torch.flip(imgs, dims=[3])
                # print(imgs)
                if self.device:
                    imgs = imgs.cuda()
                    # imgs_f = imgs_f.cuda()
                # feats = self.model['backbone'](imgs)  # d12
                # feats,_,_ = self.model['backbone'](imgs)  # d12
                
                feats, _ = self.model(imgs)  # a2-g1

                # feats = self.model['backbone'](imgs)
                # feats_f = self.model['backbone'](imgs_f)
                # _,_,feats_f,_,_,_,_ = self.model['backbone'](imgs_f)
                # mu_global = torch.nn.functional.normalize(mu_global, dim=1)
                # mu_local = torch.nn.functional.normalize(mu_local, dim=1).reshape(mu_local.shape[0], -1)
                # feats_ = torch.nn.functional.normalize(feats)
                # feats_ = torch.concat((mu_global, mu_local), dim=-1)
                feats_ = torch.nn.functional.normalize(feats, dim=1)
                # feats_ = torch.nn.functional.normalize(feats + feats_f)
                # norms = torch.unsqueeze(torch.norm(feats, dim=1), dim=1)
                # norms = torch.mm(norms, norms.t())
                # simis = torch.mm(feats, feats.t()) / (norms + 1e-5)
                simis = torch.mm(feats_, feats_.t())
                # print(simis.shape)       #(128, 128)
                pindx = np.array([2 * i for i in range(len(pair_info))])
                # print(pindx.shape)   #[0 2 4 ... 126]   (64,)
                simis = simis.data.cpu().numpy()[pindx, pindx + 1][:, np.newaxis]
                # if simi_save is None:
                #     simi_save = simis
                # else:
                #     simi_save = np.concatenate((simi_save, simis),axis=0)
                # print(simis.shape)    #(64,1)
                simi_list.extend(np.concatenate((pair_info, simis), axis=1).tolist())

            # scio.savemat(s_path+loader+'_simi.mat', {'simi':simi_save})
            self.data['similist'] = np.array(simi_list)



    def _k_folds(self):

        num_lines = len(self.data['similist'])         # 6000
        # print(num_lines)
        folds, base = [], list(range(num_lines))       #[0,1,...,5999]
        # print(base)
        for k in range(10):          # 0

            start = int(k * num_lines / 10)   
            end   = int((k + 1) * num_lines / 10)
            # print(start)      #  0      600           5400
            # print(end)        #  600    1200          6000
            test  = base[start : end]
            train = list(set(base) - set(test))
            folds.append([train, test])
        self.data['folds'] = folds


    def _cal_acc(self, index, thresh):

        gt_y, pred_y = [], []
        for row in self.data['similist'][index]:

            same = 1 if float(row[-1]) > thresh else 0
            pred_y.append(same)
            gt_y.append(int(row[-2]))
        gt_y = np.array(gt_y)
        pred_y = np.array(pred_y)
        accuracy = 1.0 * np.count_nonzero(gt_y==pred_y) / len(gt_y)
        return accuracy


    def _find_best_thresh(self, train, test):

        best_thresh, best_acc = 0, 0
        for thresh in np.arange(-1, 1, 0.005):

            acc = self._cal_acc(train, thresh)
            if best_acc < acc:
                best_acc = acc
                best_thresh = thresh
        test_acc = self._cal_acc(test, best_thresh)
        return (best_thresh, test_acc)


    def calculate_acc(self, opt_thresh = 0.45):

        gt_y       = np.array(self.data['similist'][:, -2], dtype=int)
        pred_y     = (np.array(self.data['similist'][:, -1], np.float) >= opt_thresh) * 1
        auc        = metrics.roc_auc_score(gt_y, pred_y)
        acc        = metrics.accuracy_score(gt_y, pred_y)
        recall     = metrics.recall_score(gt_y, pred_y)
        f1_score   = metrics.f1_score(gt_y, pred_y)
        precision  = metrics.precision_score(gt_y, pred_y)
        # print('auc : %.4f, acc : %.4f, precision : %.4f, recall : %.4f, f1_score : %.4f' % \
        #           (auc, acc, precision, recall, f1_score))

        # print('%s gt vs. pred %s' % ('-' * 36, '-' * 36))
        # print(metrics.classification_report(gt_y, pred_y, digits=4))
        # print(metrics.confusion_matrix(gt_y, pred_y))
        # print('-' * 85)
        return acc


    def _evaluate_one_epoch(self, loader = 'lfw_112'):

        total_eval_info = []
        for ll in loader:
            print('quicky 1v1 on %s is going ...' % ll)
            self._quickly_1v1(ll)
            self._k_folds()
            opt_thresh_list, test_acc_list = [], []
            for k in range(10):

                train, test = self.data['folds'][k]
                best_thresh, test_acc = self._find_best_thresh(train, test)
                opt_thresh_list.append(best_thresh)
                test_acc_list.append(test_acc)
                # print('fold : %2d, thresh : %.3f, test_acc : %.4f' % (k, best_thresh, test_acc))
            eval_info = {}
            eval_info['opt_thresh'] = np.mean(opt_thresh_list)
            eval_info['test_acc']   = self.calculate_acc(eval_info['opt_thresh'])
            # print('verification was finished, best_thresh : %.4f, test_acc : %.4f' % \
            #       (eval_info['opt_thresh'], eval_info['test_acc']))
            print('verification was finished, test_acc : %.4f' % \
                  (eval_info['test_acc']))
            total_eval_info.append(eval_info)
        return total_eval_info
