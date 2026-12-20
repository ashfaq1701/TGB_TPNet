# TPNet for TGB Leaderboard

This is an adapted version of [TPNet](https://github.com/lxd99/TPNet) for TGB Learderboard, where the data loading & metric computing is provided by the `py-tgb` library. The code of TPNet (i.e., TPNet.py) remains the same as its official implementation. We only added a new hyperparameter `--not_embedding` in `load_configs.py` to optionally disable the embedding model for ablation studies. Note that this option was set to False when producing the results submitted to the TGB Leaderboard.

## Environments

- python=3.9.18
- pytorch=2.0.1
- numpy=1.21.6
- pandas=1.5.3
- scikit-learn==1.3.0
- py-tgb==2.0.0
- wandb=0.18.3
- tqdm
- tabulate



## TGB-Seq

The same scripts also run the eight [TGB-Seq](https://github.com/TGB-Seq/TGB-Seq)
datasets: `ML-20M`, `Taobao`, `Yelp`, `GoogleLocal`, `Flickr`, `YouTube`,
`Patent` and `WikiLink`. Install the extra dependency as described in
`requirements.txt`, then pass the dataset by name and point `--data_root` at the
directory that holds its folder:

```{bash}
python train_link_prediction.py --prefix std --dataset_name GoogleLocal --model_name TPNet --gpu 0 \
--load_best_configs --patience 5 --num_epochs 30 --use_random_projection --data_root ./datasets
```

TGB-Seq differs from TGB in three ways that the code handles for you:

- **Negatives.** TGB-Seq ships 100 negatives per positive for the test split
  only, as one row per positive aligned to the split's order. Validation
  negatives are sampled from the destinations observed in the full graph, which
  is the pool the shipped test negatives are drawn from, with a fixed seed so
  they do not change between epochs or runs. `--num_eval_negs` sets how many
  (default 100, matching the shipped test negatives).
- **Metric.** MRR, from TGB-Seq's own evaluator, averaged over every query in
  the split rather than over per-batch means.
- **Node ids.** They already start at 1, so index 0 is free for the padded node
  and no shift is applied. TGB-Seq ships no node or edge features, so both
  feature tables are zeros.

`--load_best_configs` carries no TGB-Seq-specific tuning: TPNet was never
published on these datasets, so every hyperparameter stays at its default.
Evaluation cost scales with `--batch_size` times `--num_eval_negs`.

## DyGLib

The same scripts also run the six [DyGLib](https://github.com/yule-BUAA/DyGLib)
datasets: `wikipedia`, `reddit`, `mooc`, `lastfm`, `uci` and `Flights`. Point
`--data_root` at the directory that holds each dataset's folder; a dataset that
is not there yet is downloaded from Zenodo and md5-checked on first use:

```{bash}
python train_link_prediction.py --prefix std --dataset_name wikipedia --model_name TPNet --gpu 0 \
--load_best_configs --patience 5 --num_epochs 30 --use_random_projection --data_root ./datasets
```

DyGLib ships no negatives at all, so the loader draws them once, up front:

- **Negatives.** 1 positive to `--num_eval_negs` negatives (default 100) for
  both validation and test, drawn with CRAFT's rule for these datasets: no
  destination the source already links to at that same timestamp, and no
  repeats within a row. Seeds are fixed at 1 for validation and 2 for test, so
  the negatives are identical across epochs and across runs. The pool is every
  destination of the full graph on `wikipedia`, `reddit`, `mooc` and `lastfm`,
  whose sources and destinations are disjoint, and every node on `uci` and
  `Flights`, whose are not. `mooc` has only 97 destinations, so its rows repeat
  candidates whatever `--num_eval_negs` says.
- **Metric.** MRR over every query in the split, as for TGB-Seq.
- **Splits.** Chronological at the 0.70 and 0.85 quantiles of the timestamps,
  which is DyGLib's own split.
- **Node ids.** They already start at 1, so index 0 is free for the padded node
  and no shift is applied. Timestamps are kept as shipped, including the
  non-integral ones on `reddit`, so the time encoder still sees the real gaps.

Training negatives are unchanged: they still come from TPNet's own
`--train_negative_sample_strategy`, one per positive, not from the rule above.
`--load_best_configs` carries no DyGLib-specific tuning.

## Executing Scripts for Reproducing the TGB Leaderboard Results
#### Necessary Directories Creating
```{bash}
mkdir logs saved_results saved_models
```

#### Model Training
```{bash}
python train_link_prediction.py --prefix std --dataset_name tgbl-wiki --model_name TPNet --gpu 0 --load_best_configs \
--patience 5 --num_epochs 30 --use_random_projection

python train_link_prediction.py --prefix std --dataset_name tgbl-review --model_name TPNet --gpu 0 --load_best_configs \
--patience 5 --num_epochs 30 --use_random_projection

python train_link_prediction.py --prefix std --dataset_name tgbl-coin --model_name TPNet --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection

python train_link_prediction.py --prefix std --dataset_name tgbl-comment --model_name TPNet --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection

python train_link_prediction.py --prefix std --dataset_name tgbl-flight --model_name TPNet --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection
```

#### Reloading Model for Evaluation
```{bash}
python evaluate_link_prediction.py --prefix std --dataset_name tgbl-wiki --model_name TPNet --gpu 0 --load_best_configs --use_random_projection

python evaluate_link_prediction.py --prefix std --dataset_name tgbl-review --model_name TPNet --gpu 0 --load_best_configs --use_random_projection

python evaluate_link_prediction.py --prefix std --dataset_name tgbl-coin --model_name TPNet --gpu 0 --load_best_configs --use_random_projection

python evaluate_link_prediction.py --prefix std --dataset_name tgbl-comment --model_name TPNet --gpu 0 --load_best_configs --use_random_projection

python evaluate_link_prediction.py --prefix std --dataset_name tgbl-flight --model_name TPNet --gpu 0 --load_best_configs --use_random_projection
```
