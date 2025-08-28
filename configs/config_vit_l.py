from easydict import EasyDict as edict

# make training faster
# our RAM is 256G
# mount -t tmpfs -o size=140G  tmpfs /train_tmp
config = edict()
config.margin_list = (1.0, 0.5, 0.0)   # arcface
# config.network = "vit_b_mask_0"
config.network = "vit_b_dp01_mask_0"
# config.network = "vit_b_dp01_mask_0_adaface"
# config.network = "vit_b_dp005_mask_0"
# config.network = "vit_l_dp005_mask_0"
# config.network = "vit_l_dp005_mask_010"
config.resume = True
# config.resume = False
config.output = '/home/lxqin/yuying/ms1mv2-vvitb-dp01-mask0-adaface-high-random-gridaug-pu0.0001/'
# config.output = '/home/lxqin/yuying/ms1mv2-vitb-dp005-mask0-aug-pu0.0001-random-only/'
# config.output = '/home/lxqin/yuying/ms1mv2-vvitb-dp01-mask0-mask9-ver4-0.0001-high-pu-aug-warmup3-random-only/'
config.embedding_size = 512
# config.sample_rate = 0.6
config.sample_rate = 1.0
config.fp16 = True
# config.weight_decay = 0.05
config.weight_decay = 0.1
config.batch_size = 256
config.optimizer = "adamw"
# config.lr = 0.0001
config.lr = 0.001
config.verbose = 4000
config.dali = False
config.save_all_states=True


config.rec = "/home/bjyddx/lxqin/GFT/data/MS1MV2/"  #MS1MV2
config.num_classes = 85742
config.num_image = 5822653

# config.rec = "/raid/yuying/WebFace4M"  
# config.num_classes = 205990
# config.num_image = 4235242


config.num_epoch = 35
# config.warmup_epoch = 5
config.warmup_epoch = config.num_epoch // 10
config.val_targets = []
# config.val_targets = ["lfw","cfp_fp","cplfw","vgg2_fp","agedb_30","calfw","xqlfw","mlfw"]
