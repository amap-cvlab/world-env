MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")
# export CUDA_VISIBLE_DEVICES=4
export HYDRA_FULL_ERROR=1
export MUJOCO_GL=osmesa
NCCL_TIMEOUT=108000 torchrun --nproc_per_node=$1\
  --master_port $MASTER_PORT test.py\
  --config-name=train_rl_openvla_oft_all_task_long.yaml\
  exp_name=OpenVLA-OFT_LIBERO_LONG_eval\
  variant_name=base_bz_24\
  algo.model_seed=0\
  rollout.enabled=True \
  algo.eval_only=True\
  algo.rollouts_per_env=50\
  algo.checkpoint_path=pretrained_models/openvla-oft-5traj/openvla-7b-oft-finetuned-libero-10\
  algo.header_checkpoint=pretrained_models/openvla-oft-5traj/openvla-7b-oft-finetuned-libero-10/scale_head--15000_checkpoint.pt\
  algo.lora_adaptor_ckpt=experiments/libero/LIBERO_10/openvla/OpenVLA-OFT_libero_long_train
