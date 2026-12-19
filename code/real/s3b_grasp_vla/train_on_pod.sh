#!/usr/bin/env bash
# Train ACT on recorded demonstrations on a rented GPU, from the PC that reaches both Thor and the pod over ssh.
#
#   THOR=user@<thor ip> POD=root@<pod ip> POD_PORT=<port> code/real/s3b_grasp_vla/train_on_pod.sh pick_bag [steps]
#
# 1. Thor: convert records/demo/<task>/episode_* (record_demo.py) to a LeRobot dataset, records/lerobot/team/<task>
# 2. copy the dataset to the pod, install lerobot there (first run only), train
# 3. copy checkpoints/last/pretrained_model back to Thor: records/policies/<task>
# The pod needs a PyTorch image with sshd and this PC's public key. THOR_KEY / POD_KEY name the ssh keys to use.
set -euo pipefail
TASK=${1:?task name, e.g. pick_bag}
STEPS=${2:-30000}
REPO=team/$TASK
R='~/humanoid-hack-tokyo-3-sorting'
TMP=$(mktemp -d)
thor() { ssh ${THOR_KEY:+-i "$THOR_KEY"} -o BatchMode=yes "$THOR" "$@"; }
pod() { ssh ${POD_KEY:+-i "$POD_KEY"} -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p "$POD_PORT" "$POD" "$@"; }

echo "== 1. convert on Thor"
thor "set -e; cd $R/external/unitree_IL_lerobot; export HF_LEROBOT_HOME=$R/records/lerobot
  n=\$(ls -d $R/records/demo/$TASK/episode_* | wc -l); echo \"\$n episodes\"
  $R/.conda-lerobot/bin/python unitree_lerobot/utils/convert_unitree_json_to_lerobot.py --raw-dir $R/records/demo --repo-id $REPO --robot-type Unitree_G1_Dex1_Mono > $R/records/convert_$TASK.log 2>&1 || { tail -5 $R/records/convert_$TASK.log; exit 1; }
  du -sh $R/records/lerobot/$REPO"
thor "tar -C $R/records/lerobot -cf - $REPO" > "$TMP/data.tar"

echo "== 2. train on the pod ($STEPS steps)"
pod "mkdir -p /workspace/lerobot && tar -C /workspace/lerobot -xf -" < "$TMP/data.tar"
# lerobot 0.4.1 brings torch 2.7.1 built for CUDA 12.6, which does not run on RTX 50 cards: the cu128 build replaces it.
pod "test -x /workspace/venv/bin/lerobot-train || { python -m venv --system-site-packages /workspace/venv && /workspace/venv/bin/pip install -q 'lerobot==0.4.1' \
  && /workspace/venv/bin/pip install -q --force-reinstall --no-deps torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128; } > /workspace/pip.log 2>&1 || { tail -5 /workspace/pip.log; exit 1; }"
pod "/workspace/venv/bin/python -c 'import torch; torch.zeros(2).cuda().sum()'"
pod "set -e; rm -rf /workspace/train/$TASK; export HF_LEROBOT_HOME=/workspace/lerobot
  nohup /workspace/venv/bin/lerobot-train --dataset.repo_id=$REPO --policy.type=act --policy.push_to_hub=false --policy.device=cuda \
    --steps=$STEPS --batch_size=8 --save_freq=$STEPS --log_freq=200 --wandb.enable=false --output_dir=/workspace/train/$TASK > /workspace/train_$TASK.log 2>&1 &"
while pod "pgrep -f '[l]erobot-train' > /dev/null"; do
  pod "grep -a 'step:' /workspace/train_$TASK.log | tail -1" || true
  sleep 30
done
pod "test -d /workspace/train/$TASK/checkpoints/last/pretrained_model" || { pod "tail -20 /workspace/train_$TASK.log"; exit 1; }

echo "== 3. policy back to Thor"
pod "tar -C /workspace/train/$TASK/checkpoints/last -cf - pretrained_model" > "$TMP/policy.tar"
thor "rm -rf $R/records/policies/$TASK && mkdir -p $R/records/policies/$TASK && tar -C $R/records/policies/$TASK -xf -" < "$TMP/policy.tar"
thor "ls $R/records/policies/$TASK/pretrained_model"
rm -rf "$TMP"
echo "done: records/policies/$TASK/pretrained_model on Thor"
