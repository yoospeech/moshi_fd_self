cd /home/ysw/Documents/eee/moshi_fd_self_align

NO_TORCH_COMPILE=1 NO_CUDA_GRAPH=1 USE_HUB_KERNELS=NO OMP_NUM_THREADS=4 \
/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python -u \
  -m torch.distributed.run --standalone --nproc_per_node=1 train_full_duplex.py \
  --resume-from-checkpoint runs/lfm3_emilia_en_moshi_alignment_audio_0.1_text_1.0/checkpoint_00012000.pt \
  --output runs/lfm3_emilia_en_resume12k \
  --model models/LFM3-1.7B --disable-lfm3-triton \
  --emiliaduplex-root /home/ysw/Documents/DB/EmiliaDuplex/validation \
  --emiliaduplex-language en --min-duration 5 --max-duration 150 \
  --online-extraction --alignment-model CohereLabs/cohere-transcribe-2.0 \
  --alignment-language en --mimi-chunk-seconds 1 \
  --extraction-batch-size 4 --batch-size 4 --grad-accum 2 \
  --text-only-fraction 0.5 --gradient-checkpointing --num-workers 0 \
  --depformer-layers 4 --num-codebooks 4 \
  --text-loss-weight 1.0 --audio-loss-weight 0.1 --semantic-loss-weight 100 \
  --text-padding-weight 0.5 --pad-only-weight --optimizer adamw \
  --steps 14000 --valid-ratio 0.001 --valid-every 500 --valid-batches 4 \
  --save-every 1000 --log-every 1