from easydict import EasyDict as edict

config = edict()
config.margin_list = (1.0, 0.5, 0.0)   # arcfaces
config.network = "vit_s_dp005_mask_0"
config.resume = False
config.output = './webface4m-vits/'

config.embedding_size = 512
config.sample_rate = 1.0
config.fp16 = True
config.weight_decay = 0.1
config.lr = 0.001


config.batch_size = 256
config.optimizer = "adamw"
config.verbose = 4000
config.dali = False
config.save_all_states=True

config.num_workers = 8

config.rec = "./WebFace4M/"
config.num_classes = 205990
config.num_image = 4235242

config.num_epoch = 35
config.warmup_epoch = config.num_epoch // 10

config.val_targets = ["lfw"]

config.kl_weight = 0.0001
