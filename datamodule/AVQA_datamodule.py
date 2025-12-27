from avqa_scripts.dataloader import AVQA_dataset, ToTensor
from torch.utils.data import DataLoader
import pytorch_lightning as pl
import torchvision.transforms as transforms

class AVQA_DataModule(pl.LightningDataModule):
    def __init__(self, args):
        super().__init__()
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.args = args

    def setup(self):
        self.train_dataset = AVQA_dataset(label=self.args.label_train, audio_dir=self.args.audio_dir, video_res_dir=self.args.video_res_dir, video_dir=self.args.video_dir,
                                transform=transforms.Compose([ToTensor()]), mode_flag='train')
        self.val_dataset = AVQA_dataset(label=self.args.label_val, audio_dir=self.args.audio_dir, video_res_dir=self.args.video_res_dir, video_dir=self.args.video_dir,
                                transform=transforms.Compose([ToTensor()]), mode_flag='val')
        self.test_dataset = AVQA_dataset(label=self.args.label_test, audio_dir=self.args.audio_dir, video_res_dir=self.args.video_res_dir, video_dir=self.args.video_dir,
                                transform=transforms.Compose([ToTensor()]), mode_flag='test')

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=self.args.num_workers, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.args.batch_size, shuffle=False, num_workers=self.args.num_workers, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.args.batch_size, shuffle=False, num_workers=self.args.num_workers, pin_memory=True)