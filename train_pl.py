import sys
sys.path.append("../../APL_DETR")

import torch
import random
import numpy as np
import torch.nn as nn

from avqa_scripts.model.net_apl import APL
import torch.optim as optim

from configs.args import parser
import os
from pathlib import Path
from time import time
import json
import ast

import pytorch_lightning as pl 
from datamodule.AVQA_datamodule import AVQA_DataModule
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelSummary, DeviceStatsMonitor, LearningRateMonitor, ModelCheckpoint

class APLTrainer(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.model = APL(
            vocab_size = args.vocab_size,
            audio_input_dim = args.audio_input_dim,
            object_input_dim = args.object_input_dim,
            hidden_size = args.hidden_size,
            answer_vocab_size = args.answer_vocab_size,
            q_max_len = args.q_max_len,
            dropout_p1=args.dropout_p1,
            dropout_p2=args.dropout_p2,
            sa_encoder_layers_num = args.sa_encoder_layers_num,
            sa_nhead = args.sa_nhead,
            sa_d_model = args.sa_d_model,
            sa_dim_feedforward = args.sa_dim_feedforward,
            cx_encoder_layers_num = args.cx_encoder_layers_num,
            cx_nhead = args.cx_nhead,
            cx_d_model = args.cx_d_model,
            cx_dim_feedforward = args.cx_dim_feedforward
        )
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.total_qa = 0
        self.correct_qa = 0
        self.test_metrics = {}

    def on_train_start(self):
        # Save args
        model_save_dir = Path(self.args.model_save_dir, self.args.checkpoint_file)
        with open(os.path.join(model_save_dir, 'args.json'), 'w') as f:
            json.dump(self.args.__dict__, f)

    def training_step(self, batch, batch_idx):
        audio_feature,video_feature, bbox, target, question, ques_len, video_id, question_id = \
            batch['audio_feature'], batch['video_feature'], batch['bbox'], \
            batch['label'], batch['question'], batch['ques_len'], batch['video_id'], batch['question_id']

        out_qa, nce_loss_OQ, nce_loss_OA = self.model(audio_feature, video_feature, bbox, question, ques_len)

        loss = {}

        loss['loss_qa'] = self.criterion(out_qa, target)
        loss['loss_oq'] = nce_loss_OQ
        loss['loss_oa'] = nce_loss_OA
        loss['total_loss'] = loss['loss_qa'] + self.args.loss_oq_wei * loss['loss_oq'] + self.args.loss_oa_wei * loss['loss_oa']

        for key, value in loss.items():
            self.log(f'train_loss/{key}', value, prog_bar=True)

        return loss['total_loss']

    def on_validation_start(self):
        self.total_qa = 0
        self.correct_qa = 0

        # Test metrics
        self.on_test_start()

    def validation_step(self, batch, batch_idx):
        audio_feature,video_feature, bbox, target, question, ques_len, video_id, question_id = \
            batch['audio_feature'], batch['video_feature'], batch['bbox'], \
            batch['label'], batch['question'], batch['ques_len'], batch['video_id'], batch['question_id']

        preds_qa, nce_loss_OQ, nce_loss_OA = self.model(audio_feature, video_feature, bbox,question, ques_len)
        predicted = torch.argmax(preds_qa, dim=1)
        self.total_qa += preds_qa.size(0)
        self.correct_qa += (predicted == target).sum().item()

        loss = {}
        loss['loss_qa'] = self.criterion(preds_qa, target)
        loss['loss_oq'] = nce_loss_OQ
        loss['loss_oa'] = nce_loss_OA
        loss['total_loss'] = loss['loss_qa'] + self.args.loss_oq_wei * loss['loss_oq'] + self.args.loss_oa_wei * loss['loss_oa']

        for key, value in loss.items():
            self.log(f'val_loss/{key}', value, prog_bar=True)

        # Test metrics
        self.test_step(batch, batch_idx)

        return loss['total_loss']

    def on_validation_epoch_end(self):
        val_self_accuracy = 100 * self.correct_qa / self.total_qa
        print(f'Accuracy val_set qa: {val_self_accuracy:.2f} %', flush=True)
        self.log(f'val_accuracy', val_self_accuracy, prog_bar=True)

        # Test metrics
        self.on_test_epoch_end()

        return val_self_accuracy

    def on_test_start(self):
        self.test_metrics['total_qa'] = 0
        self.test_metrics['correct_qa'] = 0
        self.test_metrics['samples'] = json.load(open(self.args.label_test, 'r'))

        # useing index of question
        self.test_metrics['questionid_to_samples'] = {}
        for sample in self.test_metrics['samples']:
            ques_id = sample['question_id']
            if ques_id not in self.test_metrics['questionid_to_samples'].keys():
                self.test_metrics['questionid_to_samples'][ques_id] = sample
            else:
                print("question_id_duplicated:", ques_id)

        self.test_metrics['A_count'] = []
        self.test_metrics['A_cmp'] = []
        self.test_metrics['V_count'] = []
        self.test_metrics['V_loc'] = []
        self.test_metrics['AV_ext'] = []
        self.test_metrics['AV_count'] = []
        self.test_metrics['AV_loc'] = []
        self.test_metrics['AV_cmp'] = []
        self.test_metrics['AV_temp'] = []

    def test_step(self, batch, batch_idx):
        audio_feature,video_feature, bbox, target, question, ques_len, video_id, question_id = \
            batch['audio_feature'], batch['video_feature'], batch['bbox'], \
            batch['label'], batch['question'], batch['ques_len'], batch['video_id'], batch['question_id']

        preds_qa, _, _ = self.model(audio_feature, video_feature, bbox, question, ques_len)

        preds = preds_qa
        _, predicted = torch.max(preds.data, 1)
        self.test_metrics['total_qa'] += preds.size(0)
        self.test_metrics['correct_qa'] += (predicted == target).sum().item()

        question_id = question_id.tolist()

        for index, ques_id in enumerate(question_id):
            x = self.test_metrics['questionid_to_samples'][ques_id]
            type = ast.literal_eval(x['type'])

            if type[0] == 'Audio':
                if type[1] == 'Counting':
                    self.test_metrics['A_count'].append((predicted[index] == target[index]).sum().item())
                elif type[1] == 'Comparative':
                    self.test_metrics['A_cmp'].append((predicted[index] == target[index]).sum().item())
            elif type[0] == 'Visual':
                if type[1] == 'Counting':
                    self.test_metrics['V_count'].append((predicted[index] == target[index]).sum().item())
                elif type[1] == 'Location':
                    self.test_metrics['V_loc'].append((predicted[index] == target[index]).sum().item())
            elif type[0] == 'Audio-Visual':
                if type[1] == 'Existential':
                    self.test_metrics['AV_ext'].append((predicted[index] == target[index]).sum().item())
                elif type[1] == 'Counting':
                    self.test_metrics['AV_count'].append((predicted[index] == target[index]).sum().item())
                elif type[1] == 'Location':
                    self.test_metrics['AV_loc'].append((predicted[index] == target[index]).sum().item())
                elif type[1] == 'Comparative':
                    self.test_metrics['AV_cmp'].append((predicted[index] == target[index]).sum().item())
                elif type[1] == 'Temporal':
                    self.test_metrics['AV_temp'].append((predicted[index] == target[index]).sum().item())

    def on_test_epoch_end(self):
        final_result = {}
        final_result['Audio Counting Accuracy'] = 100 * sum(self.test_metrics["A_count"]) / len(self.test_metrics["A_count"])
        final_result['Audio Cmp Accuracy'] = 100 * sum(self.test_metrics["A_cmp"]) / len(self.test_metrics["A_cmp"])
        final_result['Audio Accuracy'] = 100 * (sum(self.test_metrics["A_count"]) + sum(self.test_metrics["A_cmp"])) / (len(self.test_metrics["A_count"]) + len(self.test_metrics["A_cmp"]))
        final_result['Visual Counting Accuracy'] = 100 * sum(self.test_metrics["V_count"]) / len(self.test_metrics["V_count"])
        final_result['Visual Loc Accuracy'] = 100 * sum(self.test_metrics["V_loc"]) / len(self.test_metrics["V_loc"])
        final_result['Visual Accuracy'] = 100 * (sum(self.test_metrics["V_count"]) + sum(self.test_metrics["V_loc"])) / (len(self.test_metrics["V_count"]) + len(self.test_metrics["V_loc"]))
        final_result['AV Ext Accuracy'] = 100 * sum(self.test_metrics["AV_ext"]) / len(self.test_metrics["AV_ext"])
        final_result['AV Loc Accuracy'] = 100 * sum(self.test_metrics["AV_loc"]) / len(self.test_metrics["AV_loc"])
        final_result['AV counting Accuracy'] = 100 * sum(self.test_metrics["AV_count"]) / len(self.test_metrics["AV_count"])
        final_result['AV Cmp Accuracy'] = 100 * sum(self.test_metrics["AV_cmp"]) / len(self.test_metrics["AV_cmp"])
        final_result['AV Temporal Accuracy'] = 100 * sum(self.test_metrics["AV_temp"]) / len(self.test_metrics["AV_temp"])
        final_result['AV Accuracy'] = 100 * (sum(self.test_metrics["AV_count"]) + sum(self.test_metrics["AV_loc"]) + sum(self.test_metrics["AV_ext"]) + sum(self.test_metrics["AV_temp"]) + sum(self.test_metrics["AV_cmp"])) / (len(self.test_metrics["AV_count"]) + len(self.test_metrics["AV_loc"]) + len(self.test_metrics["AV_ext"]) + len(self.test_metrics["AV_temp"]) + len(self.test_metrics["AV_cmp"]))
        final_result['Overall Accuracy'] = 100 * self.test_metrics['correct_qa'] / self.test_metrics['total_qa']

        for key, value in final_result.items():
            self.log(f'test_metrics/{key}', value, prog_bar=True)
            print(f'{key}: {value:.2f} %')

        with open(f"{self.args.ckpt_path.replace('.ckpt', '')}_test_metrics.json", 'w') as f:
            f.write(json.dumps(final_result))

    def configure_optimizers(self):
        # optimizer = optim.Adam(self.parameters(), lr=self.args.lr)
        optimizer = optim.AdamW(self.parameters(), lr=self.args.lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epochs, eta_min=1e-6)
        return [optimizer], [scheduler]
            
def main():
    start_time = time()
    
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = APLTrainer(args)
    datamodule = AVQA_DataModule(args)
    datamodule.setup()

    if args.mode == 'train':
        train_loader = datamodule.train_dataloader()
        val_loader = datamodule.val_dataloader()

        strategy = DDPStrategy()
        save_model_folder = Path(args.model_save_dir, args.checkpoint_file)
        tb_logger = TensorBoardLogger(save_dir=save_model_folder)

        trainer = pl.Trainer(
            accelerator='gpu',
            devices=args.num_devices,
            strategy=strategy,
            max_epochs=args.epochs,
            logger=tb_logger,
            log_every_n_steps=1,
            check_val_every_n_epoch=1,
            enable_checkpointing=True,
            num_sanity_val_steps=4,
            precision='16',
            callbacks=[
                ModelSummary(max_depth=3),
                LearningRateMonitor(logging_interval='epoch'),
                ModelCheckpoint(save_top_k=3,
                                monitor='test_metrics/Overall Accuracy',
                                mode='max',
                                save_last=True,
                                ),
                DeviceStatsMonitor(cpu_stats=True)
            ],
            accumulate_grad_batches=1,
            gradient_clip_val=3.0,
        )

        trainer.fit(model, train_loader, val_loader)
        
        end_time = time()
        print(f"Training time: {end_time - start_time} seconds")
    elif args.mode == 'test':
        model = APLTrainer.load_from_checkpoint(args.ckpt_path, args=args)
        test_loader = datamodule.test_dataloader()
        trainer = pl.Trainer(
            accelerator='gpu',
            devices=args.num_devices,
            strategy=DDPStrategy()
        )
        trainer.test(model, test_loader)

if __name__ == '__main__':
    main()