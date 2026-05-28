#!/bin/tcsh

set envs = (
  halfcheetah-medium-v2
  hopper-medium-v2
  walker2d-medium-v2
  halfcheetah-medium-replay-v2
  hopper-medium-replay-v2
  walker2d-medium-replay-v2
  halfcheetah-medium-expert-v2
  hopper-medium-expert-v2
  walker2d-medium-expert-v2
  antmaze-umaze-v0
  antmaze-umaze-diverse-v0
  antmaze-medium-play-v0
  antmaze-medium-diverse-v0
  antmaze-large-play-v0
  antmaze-large-diverse-v0
  pen-human-v1
  pen-cloned-v1
  kitchen-complete-v0
  kitchen-partial-v0
  kitchen-mixed-v0
)

set DATE = `date '+%Y%m%d_%H%M'`
echo "Save as: $DATE"
mkdir -p log/$DATE

set seeds = (1 2 3 4 5)

foreach env ($envs)
  foreach seed ($seeds)
    set logfile = log/$DATE/${env}_gtp_seed${seed}.log
    echo python -m trainers.gtp --env_name $env --exp gtp${seed} --seed $seed --save_best_model --lr_decay "output log to: $logfile" &
    nohup python -W ignore -m trainers.gtp \
      --env_name $env \
      --exp gtp${seed} \
      --seed $seed \
      --save_best_model \
      --lr_decay \
    >> $logfile 2>&1 &
  end
end

wait
