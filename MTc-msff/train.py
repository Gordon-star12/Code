from utils.costum_callbacks import TimeEstimatorCallback
import pytorch_lightning as pl
from argparse import ArgumentParser
from pytorch_lightning.loggers import WandbLogger
import torch
import wandb
import os
import yaml
from easydict import EasyDict
import sys
from models.mtc_msffnet import MTC_MSFFNet  # 确保你创建了这个文件
from pl_wrap import PlModelWrapMTC           # 确保你在 pl_wrap.py 定义了它

# per model and data imports:
from utils.costum_callbacks import CheckpointCallbackBrainage, CheckpointCallbackAD
from utils.utils import get_class_weight
from pl_wrap import PlModelWrapADcls, PlModelWrapBrainAge
from data_utils.ADNI_data_handler import ADNIDataModule
from data_utils.BrainAge_data_handler import BrainAgeDataModule
from models.Hyperfusion.HyperFusion_AD_model import *
from models.Hyperfusion.HyperFusion_brainage_model import *
from models.Film_DAFT_preactive.models_film_daft import *
from models.base_models import *
from models.concat_models import *

def main(config: EasyDict):
    # wandb logger
    logger = wandb_interface(config)

    # Create the data module:
    data_module_name = config.data_module.pop("data_module_name")
    data_module = globals()[data_module_name](config.data_module)
    config.data_module_instance = data_module

    # add and change some configurations w.r.t the task (config.task)
    arrange_config4task(config)

    # build the model
    model_name = config.model.pop("model_name")
    # --- 注入模型初始化所需的缺失参数 ---
    config.model.split_seed = config.data_module.dataset_cfg.split_seed
    config.model.features_set = config.data_module.dataset_cfg.features_set
    config.model.data_fold = config.data_module.dataset_cfg.fold
    config.model.checkpoint_dir = config.checkpointing.ckpt_dir
    config.model.train_loader = data_module.train_dataloader()  # 对应你模型里的需求
    # ----------------------------------

    # 现在再运行这行就不会报 KeyError 了
    model = globals()[model_name](**config.model)

    # wrap the model with its relevant pytorch lightning model
    config.lightning_wrapper.model = model
    lightning_wrapper_name = config.lightning_wrapper.pop("wrapper_name")
    config.lightning_wrapper.class_names = config.data_module.class_names
    pl_model = globals()[lightning_wrapper_name](**config.lightning_wrapper)

    # Callbacks:
    callbacks = [TimeEstimatorCallback(config.trainer.epochs)]
    if config.checkpointing.enable:
        callbacks += [config.checkpointing.CheckpointCallback(**config.checkpointing.callback_kwargs)]

    if len(config.trainer.gpu) > 1:
        strategy = "dp"
    else:
        strategy = None

    # Create the trainer:
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=config.trainer.gpu,
        strategy="auto",
        default_root_dir=config.checkpointing.ckpt_dir,

        logger=logger,
        callbacks=callbacks,

        max_epochs=config.trainer.epochs,
        fast_dev_run=False,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        overfit_batches=config.trainer.overfit_batches,

        enable_checkpointing=config.checkpointing.enable,
    )

    if not config.checkpointing.continue_train_from_ckpt:
        trainer.fit(pl_model, datamodule=data_module)


def arrange_config4task(config: EasyDict):
    """

    :type config: EasyDict
    """
    # --- train.py 中的修改部分 ---

    def arrange_config4task(config: EasyDict):
        # 原有的任务判断
        if config.task == "AD_classification":
            # ... 原有代码 ...
            pass

        # --- 新增：适配 MTC-MSFFNet 论文的任务 ---
        elif config.task == "MTC_AD_classification":
            # 1. 指定模型名称（对应 models/mtc_msffnet.py 中的类名）
            config.model.model_name = "MTC_MSFFNet"

            # 2. 设置论文提到的超参数
            config.trainer.epochs = 100
            config.lightning_wrapper.lr = 0.0001
            config.lightning_wrapper.weight_decay = 0.0001

            # 3. 这里的类别数需要根据论文设置：任务1(3类)，任务2(2类)
            # 注意：由于是多任务，你的数据模块需要返回两组标签
            config.model.num_classes_task1 = 3  # CN, MCI, AD
            config.model.num_classes_task2 = 2  # sMCI, pMCI

            # 4. 指定训练包装器（Wrapper）
            # 如果你新建了专门处理双任务 Loss 的包装器，在这里指定
            config.lightning_wrapper.wrapper_name = "PlModelWrapMTC"

            # 5. 指定 Checkpoint 回调
            config.checkpointing.CheckpointCallback = CheckpointCallbackAD
            config.checkpointing.callback_kwargs = dict(
                ckpt_dir=config.checkpointing.ckpt_dir,
                experiment_name=config.experiment_name,
                data_fold=config.data_module.dataset_cfg.fold
            )



    if not config.task != "brain_age_prediction":
        config.model.train_loader = config.data_module_instance.train_dataloader()
    config.model.GPU = config.trainer.gpu

    config.lightning_wrapper.batch_size = config.data_module.batch_size

        # for checkpointing

    config.checkpointing.CheckpointCallback = CheckpointCallbackBrainage
    config.checkpointing.callback_kwargs = dict(
            ckpt_dir=config.checkpointing.ckpt_dir,
            experiment_name=config.experiment_name,
        )


def wandb_interface(config: EasyDict):
    return False
    wandb_args = config.wandb

    # 1. 检查是否启用了 wandb
    if wandb_args.sweep or wandb_args.enable:

        # 针对 Windows 环境下可能出现的 401 错误，强制确保模式正确
        # 如果你依然遇到报错，可以将下面这行改为 os.environ["WANDB_MODE"] = "offline"
        os.environ["WANDB_MODE"] = "online"

        if wandb_args.sweep:
            wandb.init()
            for key in wandb.config.keys():
                wandb_args[key] = wandb.config[key]
            config.trainer.gpu = [0]

        os.makedirs(wandb_args.logs_dir, exist_ok=True)

        if config.task == "AD_classification":
            exp_name = config.experiment_name + f"-f{config.data_module.dataset_cfg.fold}"
        else:
            exp_name = config.experiment_name

        # 2. 修改 WandbLogger 初始化
        # 添加 settings 选项以显式处理权限
        logger = WandbLogger(
            project=wandb_args.project_name,
            name=exp_name,
            save_dir=wandb_args.logs_dir,
            entity=wandb_args.get("entity", None),  # 建议在 config 中添加 entity（你的用户名）
            offline=False,  # 强制在线同步
            anonymous=None  # 禁用匿名模式，防止 401 冲突
        )

        def flatten_dict(d, parent_key='', sep='_'):
            items = {}
            for k, v in d.items():
                # 过滤掉无法序列化的对象，防止 logger.experiment 报错
                if k == "data_module_instance" or k == "CheckpointCallback":
                    continue

                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, (dict, EasyDict)):
                    items.update(flatten_dict(v, new_key, sep=sep))
                else:
                    items[new_key] = v
            return items

        # 3. 关键修改：使用 try-except 保护配置更新
        try:
            # Pytorch Lightning 推荐使用这种方式更新配置
            full_config = flatten_dict(config)
            logger.log_hyperparams(full_config)
        except Exception as e:
            print(f"Wandb config update failed: {e}")

    else:
        logger = False
    return logger


if __name__ == '__main__':
    default_cfg_path = os.path.join(os.getcwd(), "experiments", "AD_classification", "default_train_config.yml")
    # default_cfg_path = os.path.join(os.getcwd(), "experiments", "brain_age_prediction", "default_train_config.yml")

    parser = ArgumentParser()
    parser.add_argument('-c', '--config_path', default=default_cfg_path, type=str, help="path to YAML config file")
    parser.add_argument('-d', '--debug', action='store_true', default=False)
    args = parser.parse_args()

    assert os.path.exists(args.config_path), f"config file '{args.config_path}' does not exist!"
    with open(args.config_path, 'r') as file:
        config = EasyDict(yaml.safe_load(file))

    # debug mode using an IDE
    ide_debug_mode = any('pydevd' in s for s in sys.modules)
    if args.debug or ide_debug_mode:
        print("debug mode activated!")

        config_path = "/path/to/config.yml"
        with open(config_path, 'r') as file:
            config = EasyDict(yaml.safe_load(file))

        config.data_module.num_workers = 0
        config.trainer.gpu = [1]
        config.wandb.enable = False
        config.data_module.dataset_cfg.load2ram = False

    main(config)
