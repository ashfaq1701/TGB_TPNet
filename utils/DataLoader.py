import logging
import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import pandas as pd
from tgb.linkproppred.dataset import LinkPropPredDataset


class CustomizedDataset(Dataset):
    def __init__(self, indices_list: list):
        """
        Customized dataset.
        :param indices_list: list, list of indices
        """
        super(CustomizedDataset, self).__init__()

        self.indices_list = indices_list

    def __getitem__(self, idx: int):
        """
        get item at the index in self.indices_list
        :param idx: int, the index
        :return:
        """
        return self.indices_list[idx]

    def __len__(self):
        return len(self.indices_list)


def get_idx_data_loader(indices_list: list, batch_size: int, shuffle: bool):
    """
    get data loader that iterates over indices
    :param indices_list: list, list of indices
    :param batch_size: int, batch size
    :param shuffle: boolean, whether to shuffle the data
    :return: data_loader, DataLoader
    """
    dataset = CustomizedDataset(indices_list=indices_list)

    data_loader = DataLoader(dataset=dataset,
                             batch_size=batch_size,
                             shuffle=shuffle,
                             drop_last=False)
    return data_loader


class Data:

    def __init__(self, src_node_ids: np.ndarray, dst_node_ids: np.ndarray, node_interact_times: np.ndarray,
                 edge_ids: np.ndarray, labels: np.ndarray, neg_samples: np.ndarray = None):
        """
        Data object to store the nodes interaction information.
        :param src_node_ids: ndarray
        :param dst_node_ids: ndarray
        :param node_interact_times: ndarray
        :param edge_ids: ndarray
        :param labels: ndarray
        :param neg_samples: ndarray, (num_interactions, num_neg_samples), negatives shipped with the split
        """
        self.src_node_ids = src_node_ids
        self.dst_node_ids = dst_node_ids
        self.node_interact_times = node_interact_times
        self.edge_ids = edge_ids
        self.labels = labels
        self.num_interactions = len(src_node_ids)
        self.unique_node_ids = set(src_node_ids) | set(dst_node_ids)
        self.num_unique_nodes = len(self.unique_node_ids)
        self.neg_samples = neg_samples
        if neg_samples is None:
            self.num_neg_samples = 0
        else:
            assert neg_samples.shape[0] == self.num_interactions, \
                f'Shipped negatives ({neg_samples.shape[0]} rows) are not row-aligned to ' \
                f'the {self.num_interactions} positives of this split!'
            self.num_neg_samples = neg_samples.shape[1]


def convert_discrete_time_to_second(df: pd.DataFrame, granularity):
    ts = sorted(list(set(df['ts'].tolist())))
    rank = np.arange(len(ts), dtype=np.float64) * granularity
    ts2rank = dict(zip(ts, rank))
    df['ts'] = df['ts'].map(lambda x: ts2rank[x])
    return df


TGB_SEQ_DATA_NAME = ["ML-20M", "Taobao", "Yelp", "GoogleLocal",
                     "Flickr", "YouTube", "Patent", "WikiLink"]

DYGLIB_DATA_NAME = ["wikipedia", "reddit", "mooc", "lastfm", "uci", "Flights"]
# sources and destinations are disjoint on these four, so negatives stay destinations
DYGLIB_BIPARTITE = {"wikipedia", "reddit", "mooc", "lastfm"}
DYGLIB_VAL_QUANTILE, DYGLIB_TEST_QUANTILE = 0.70, 0.85
DYGLIB_ZENODO_RECORD = "https://zenodo.org/api/records/7213796"


data_num_nodes_map = {
    "tgbl-wiki": 9227,
    # py-tgb==2.0.0 yields 352637 nodes for tgbl-review v2; 651226 is from another version
    "tgbl-review": 352637,
    "tgbl-coin": 638486,
    "tgbl-comment": 994790,
    "tgbl-flight": 18143,
    "tgbn-trade": 255,
    "tgbn-genre": 992,
    "tgbn-reddit": 11068
}

data_num_edges_map = {
    "tgbl-wiki": 157474,
    "tgbl-review": 4873540,
    "tgbl-coin": 22809486,
    "tgbl-comment": 44314507,
    "tgbl-flight": 67169570,
    "tgbn-trade": 507497,
    "tgbn-genre": 17858395,
    "tgbn-reddit": 27174118
}


def log_split_sizes(full_data, train_data, val_data, test_data, node_raw_features,
                    edge_raw_features, logger: logging.Logger):
    """Report the split sizes and feature dimensions of a loaded dataset."""
    for name, split in (("", full_data), ("training ", train_data),
                        ("validation ", val_data), ("test ", test_data)):
        logger.info("The {}dataset has {} interactions, involving {} different nodes".format(
            name, split.num_interactions, split.num_unique_nodes))
    logger.info(
        f"Dimension of node feature is {node_raw_features.shape[1]}, "
        f"Dimension of edge feature is {edge_raw_features.shape[1]}")


def monotone_times(time: np.ndarray) -> np.ndarray:
    """Float64 timestamps; a non-integral series falls back to a dense rank."""
    t = np.asarray(time, dtype=np.float64)
    if np.isfinite(t).all() and np.array_equal(t, np.floor(t)):
        return t
    return np.searchsorted(np.unique(t), t).astype(np.float64)


def padded_features(features, num_rows: int) -> np.ndarray:
    """Features with a zero row 0 for the padded node/edge; zeros when none are shipped."""
    if features is None:
        return np.zeros((num_rows + 1, 1))
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 1:
        features = features[:, np.newaxis]
    return np.vstack([np.zeros((1, features.shape[1])), features])


def get_tgb_seq_data(dataset_name: str, data_root: str, logger: logging.Logger):
    """
    load a TGB-Seq dataset, which ships negatives for the test split only
    :param dataset_name: str, dataset name
    :param data_root: str, directory holding the dataset folder
    :param logger:
    :return:
    """
    from tgb_seq.LinkPred.dataloader import TGBSeqLoader

    data = TGBSeqLoader(name=dataset_name, root=data_root)

    src_node_ids = np.asarray(data.src_node_ids, dtype=np.longlong)
    dst_node_ids = np.asarray(data.dst_node_ids, dtype=np.longlong)
    node_interact_times = monotone_times(data.node_interact_times)

    # TGB-Seq node ids already start from 1, so index 0 is free for the padded node
    assert src_node_ids.min() >= 1 and dst_node_ids.min() >= 1, \
        f"Node index of {dataset_name} should start from 1!"
    max_node_id = int(max(src_node_ids.max(), dst_node_ids.max()))

    edge_ids = np.arange(1, len(src_node_ids) + 1, dtype=np.longlong)
    labels = np.zeros(len(src_node_ids))

    node_raw_features = padded_features(data.node_features, max_node_id)
    edge_raw_features = padded_features(data.edge_features, len(src_node_ids))

    MAX_FEAT_DIM = 172
    assert MAX_FEAT_DIM >= node_raw_features.shape[1], \
        f'Node feature dimension in dataset {dataset_name} is bigger than {MAX_FEAT_DIM}!'
    assert MAX_FEAT_DIM >= edge_raw_features.shape[1], \
        f'Edge feature dimension in dataset {dataset_name} is bigger than {MAX_FEAT_DIM}!'

    # the loader hands these back as pandas Series over the edgelist
    train_mask = np.asarray(data.train_mask, dtype=bool)
    val_mask = np.asarray(data.val_mask, dtype=bool)
    test_mask = np.asarray(data.test_mask, dtype=bool)
    test_ns = data.negative_samples
    if test_ns is None:
        raise FileNotFoundError(
            f"TGB-Seq test negatives for {dataset_name!r} were not found under {data_root}; "
            f"they normally download with the dataset.")
    logger.info(f"Using the test negatives shipped with TGB-Seq, "
                f"{test_ns.shape[1]} per positive")

    full_data = Data(src_node_ids=src_node_ids, dst_node_ids=dst_node_ids,
                     node_interact_times=node_interact_times, edge_ids=edge_ids, labels=labels)
    train_data = Data(src_node_ids=src_node_ids[train_mask], dst_node_ids=dst_node_ids[train_mask],
                      node_interact_times=node_interact_times[train_mask],
                      edge_ids=edge_ids[train_mask], labels=labels[train_mask])
    val_data = Data(src_node_ids=src_node_ids[val_mask], dst_node_ids=dst_node_ids[val_mask],
                    node_interact_times=node_interact_times[val_mask],
                    edge_ids=edge_ids[val_mask], labels=labels[val_mask])
    test_data = Data(src_node_ids=src_node_ids[test_mask], dst_node_ids=dst_node_ids[test_mask],
                     node_interact_times=node_interact_times[test_mask],
                     edge_ids=edge_ids[test_mask], labels=labels[test_mask],
                     neg_samples=np.asarray(test_ns, dtype=np.longlong))

    log_split_sizes(full_data, train_data, val_data, test_data, node_raw_features,
                    edge_raw_features, logger)
    # TGB-Seq has no val negatives to query and always scores with MRR
    return (node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data,
            None, "mrr")


def _fetch_dyglib(dataset_name: str, data_dir: str, csv_path: str, npy_path: str):
    """Download and md5-check <name>.zip from Zenodo, keeping ml_<name>.csv/.npy."""
    import hashlib
    import shutil
    import subprocess
    import zipfile

    import requests

    record = requests.get(DYGLIB_ZENODO_RECORD, timeout=60)
    record.raise_for_status()
    files = {f["key"]: f for f in record.json()["files"]}
    entry = files.get(f"{dataset_name}.zip")
    if entry is None:
        available = sorted(k[:-4] for k in files if k.endswith(".zip"))
        raise ValueError(f"DyGLib dataset {dataset_name!r} is not in the Zenodo record; "
                         f"available: {available}")

    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, f"{dataset_name}.zip.part")
    md5 = hashlib.md5()
    with requests.get(entry["links"]["self"], stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                md5.update(chunk)

    expected = entry["checksum"].split(":", 1)[1]
    if md5.hexdigest() != expected:
        os.remove(zip_path)
        raise IOError(f"DyGLib {dataset_name}.zip failed its md5 check "
                      f"(got {md5.hexdigest()}, record says {expected}); removed, retry.")

    wanted = {f"{dataset_name}/ml_{dataset_name}.csv": csv_path,
              f"{dataset_name}/ml_{dataset_name}.npy": npy_path}
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for member, dest in wanted.items():
                with zf.open(member) as packed, open(dest, "wb") as out:
                    shutil.copyfileobj(packed, out)
    except NotImplementedError:
        # Deflate64, which reddit.zip uses, needs Info-ZIP
        subprocess.run(["unzip", "-o", "-j", zip_path, *wanted, "-d", data_dir], check=True,
                       stdout=subprocess.DEVNULL)
    os.remove(zip_path)


def get_dyglib_data(dataset_name: str, data_root: str, logger: logging.Logger,
                    num_eval_negs: int = 100):
    """
    load a DyGLib dataset, which ships no negatives, and draw fixed collision-free ones
    :param dataset_name: str, dataset name
    :param data_root: str, directory holding the dataset folder
    :param logger:
    :param num_eval_negs: int, negatives drawn per positive for validation and test
    :return:
    """
    from utils.dyglib_negatives import sample_collision_free

    data_dir = os.path.join(data_root, dataset_name)
    csv_path = os.path.join(data_dir, f"ml_{dataset_name}.csv")
    npy_path = os.path.join(data_dir, f"ml_{dataset_name}.npy")
    if not (os.path.exists(csv_path) and os.path.exists(npy_path)):
        logger.info(f"Downloading {dataset_name}.zip from Zenodo into {data_dir}")
        _fetch_dyglib(dataset_name, data_dir, csv_path, npy_path)

    df = pd.read_csv(csv_path)
    edge_feat_table = np.load(npy_path)

    src_node_ids = df.u.to_numpy(dtype=np.longlong)
    dst_node_ids = df.i.to_numpy(dtype=np.longlong)
    # DyGLib timestamps are seconds and are not integral on every dataset, so they are kept
    # as shipped: ranking them would discard the gaps the time encoder reads
    node_interact_times = df.ts.to_numpy(dtype=np.float64)
    edge_ids = df.idx.to_numpy(dtype=np.longlong)
    labels = df.label.to_numpy(dtype=np.float64)

    assert np.all(np.diff(node_interact_times) >= 0), \
        f"Edges of {dataset_name} are not in time order!"
    # DyGLib node and edge ids already start from 1, so index 0 is free for the padded row
    assert src_node_ids.min() >= 1 and dst_node_ids.min() >= 1, \
        f"Node index of {dataset_name} should start from 1!"
    assert edge_ids.min() == 1, f"Edge index of {dataset_name} should start from 1!"
    max_node_id = int(max(src_node_ids.max(), dst_node_ids.max()))

    # DyGLib ships edge features only, with a zero row 0 already in place
    node_raw_features = padded_features(None, max_node_id)
    edge_raw_features = padded_features(edge_feat_table[edge_ids], len(src_node_ids))

    MAX_FEAT_DIM = 172
    assert MAX_FEAT_DIM >= node_raw_features.shape[1], \
        f'Node feature dimension in dataset {dataset_name} is bigger than {MAX_FEAT_DIM}!'
    assert MAX_FEAT_DIM >= edge_raw_features.shape[1], \
        f'Edge feature dimension in dataset {dataset_name} is bigger than {MAX_FEAT_DIM}!'

    val_time, test_time = np.quantile(
        node_interact_times, [DYGLIB_VAL_QUANTILE, DYGLIB_TEST_QUANTILE])
    train_mask = node_interact_times <= val_time
    val_mask = (node_interact_times > val_time) & (node_interact_times <= test_time)
    test_mask = node_interact_times > test_time

    # negatives are drawn from the destinations of the full graph, or from every node when
    # the graph is not bipartite, which is the pool CRAFT and TWGem draw from
    is_bipartite = dataset_name in DYGLIB_BIPARTITE
    pool_ids = [dst_node_ids] if is_bipartite else [dst_node_ids, src_node_ids]
    eval_pool = np.unique(np.concatenate(pool_ids)).astype(np.int32)
    if len(eval_pool) <= num_eval_negs:
        logger.info(f"{dataset_name} has only {len(eval_pool)} candidates for "
                    f"{num_eval_negs} negatives, so rows repeat candidates")

    # seeds are fixed, not per run, so every epoch and every run scores the same negatives
    neg_samples = {}
    for split_name, mask, seed in (("validation", val_mask, 1), ("test", test_mask, 2)):
        neg_samples[split_name] = sample_collision_free(
            src_node_ids[mask], dst_node_ids[mask], node_interact_times[mask],
            eval_pool, num_eval_negs, seed).astype(np.longlong)
    logger.info(f"Drew {num_eval_negs} uniform collision-free negatives per positive for "
                f"validation and test, over {len(eval_pool)} "
                f"{'destinations' if is_bipartite else 'nodes'} of the full graph")

    full_data = Data(src_node_ids=src_node_ids, dst_node_ids=dst_node_ids,
                     node_interact_times=node_interact_times, edge_ids=edge_ids, labels=labels)
    train_data = Data(src_node_ids=src_node_ids[train_mask], dst_node_ids=dst_node_ids[train_mask],
                      node_interact_times=node_interact_times[train_mask],
                      edge_ids=edge_ids[train_mask], labels=labels[train_mask])
    val_data = Data(src_node_ids=src_node_ids[val_mask], dst_node_ids=dst_node_ids[val_mask],
                    node_interact_times=node_interact_times[val_mask],
                    edge_ids=edge_ids[val_mask], labels=labels[val_mask],
                    neg_samples=neg_samples["validation"])
    test_data = Data(src_node_ids=src_node_ids[test_mask], dst_node_ids=dst_node_ids[test_mask],
                     node_interact_times=node_interact_times[test_mask],
                     edge_ids=edge_ids[test_mask], labels=labels[test_mask],
                     neg_samples=neg_samples["test"])

    log_split_sizes(full_data, train_data, val_data, test_data, node_raw_features,
                    edge_raw_features, logger)
    # both eval splits carry their own negatives, and DyGLib is scored with MRR here
    return (node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data,
            None, "mrr")


def get_link_prediction_data(dataset_name: str, logger: logging.Logger,
                             data_root: str = "datasets",
                             num_eval_negs: int = 100):
    """
    generate data for link prediction task (inductive & transductive settings)
    :param dataset_name: str, dataset name
    :param logger:
    :param data_root: str, directory holding TGB-Seq datasets
    :param num_eval_negs: int, negatives drawn per positive on DyGLib
    :return: node_raw_features, edge_raw_features, (np.ndarray),
            full_data, train_data, val_data, test_data, new_node_val_data, new_node_test_data, (Data object)
    """
    if dataset_name in TGB_SEQ_DATA_NAME:
        return get_tgb_seq_data(dataset_name=dataset_name, data_root=data_root, logger=logger)
    if dataset_name in DYGLIB_DATA_NAME:
        return get_dyglib_data(dataset_name=dataset_name, data_root=data_root,
                               logger=logger, num_eval_negs=num_eval_negs)

    dataset = LinkPropPredDataset(
        name=dataset_name, root="datasets", preprocess=True)
    data = dataset.full_data

    src_node_ids = data['sources'].astype(np.longlong)
    dst_node_ids = data['destinations'].astype(np.longlong)
    node_interact_times = data['timestamps'].astype(np.float64)
    edge_ids = data['edge_idxs'].astype(np.longlong)
    labels = data['edge_label']
    edge_raw_features = data['edge_feat'].astype(np.float64)
    # deal with edge features whose shape has only one dimension
    if len(edge_raw_features.shape) == 1:
        edge_raw_features = edge_raw_features[:, np.newaxis]
    # currently, we do not consider edge weights
    # edge_weights = data['w'].astype(np.float64)

    num_edges = edge_raw_features.shape[0]
    assert num_edges == data_num_edges_map[dataset_name], 'Number of edges are not matched!'

    # union to get node set
    num_nodes = len(set(src_node_ids) | set(dst_node_ids))
    assert num_nodes == data_num_nodes_map[dataset_name], f'Number of nodes are not matched! {num_nodes} vs {data_num_nodes_map[dataset_name]}'

    assert src_node_ids.min() == 0 or dst_node_ids.min(
    ) == 0, "Node index should start from 0!"
    assert edge_ids.min() == 0 or edge_ids.min(
    ) == 1, "Edge index should start from 0 or 1!"
    # we notice that the edge id on the datasets (except for tgbl-wiki) starts from 1, so we manually minus the edge ids by 1
    if edge_ids.min() == 1:
        print(f"Manually minus the edge indices by 1 on {dataset_name}")
        edge_ids = edge_ids - 1
    assert edge_ids.min() == 0, "After correction, edge index should start from 0!"

    train_mask = dataset.train_mask
    val_mask = dataset.val_mask
    test_mask = dataset.test_mask
    eval_neg_edge_sampler = dataset.negative_sampler
    dataset.load_val_ns()
    dataset.load_test_ns()
    eval_metric_name = dataset.eval_metric

    # note that in our data preprocess pipeline, we add an extra node and edge with index 0 as the padded node/edge for convenience of model computation,
    # therefore, for TGB, we also manually add the extra node and edge with index 0
    src_node_ids = src_node_ids + 1
    dst_node_ids = dst_node_ids + 1
    edge_ids = edge_ids + 1

    MAX_FEAT_DIM = 172
    if 'node_feat' not in data.keys():
        node_raw_features = np.zeros((num_nodes, 1))
    else:
        node_raw_features = data['node_feat'].astype(np.float64)
        # deal with node features whose shape has only one dimension
        if len(node_raw_features.shape) == 1:
            node_raw_features = node_raw_features[:, np.newaxis]

    # add feature of padded node and padded edge
    node_raw_features = np.vstack([np.zeros(node_raw_features.shape[1])[
                                  np.newaxis, :], node_raw_features])
    edge_raw_features = np.vstack([np.zeros(edge_raw_features.shape[1])[
                                  np.newaxis, :], edge_raw_features])

    assert MAX_FEAT_DIM >= node_raw_features.shape[
        1], f'Node feature dimension in dataset {dataset_name} is bigger than {MAX_FEAT_DIM}!'
    assert MAX_FEAT_DIM >= edge_raw_features.shape[
        1], f'Edge feature dimension in dataset {dataset_name} is bigger than {MAX_FEAT_DIM}!'

    full_data = Data(src_node_ids=src_node_ids, dst_node_ids=dst_node_ids, node_interact_times=node_interact_times,
                     edge_ids=edge_ids, labels=labels)
    train_data = Data(src_node_ids=src_node_ids[train_mask], dst_node_ids=dst_node_ids[train_mask],
                      node_interact_times=node_interact_times[train_mask], edge_ids=edge_ids[train_mask],
                      labels=labels[train_mask])
    val_data = Data(src_node_ids=src_node_ids[val_mask], dst_node_ids=dst_node_ids[val_mask],
                    node_interact_times=node_interact_times[val_mask], edge_ids=edge_ids[val_mask],
                    labels=labels[val_mask])
    test_data = Data(src_node_ids=src_node_ids[test_mask], dst_node_ids=dst_node_ids[test_mask],
                     node_interact_times=node_interact_times[test_mask], edge_ids=edge_ids[test_mask],
                     labels=labels[test_mask])

    log_split_sizes(full_data, train_data, val_data, test_data, node_raw_features,
                    edge_raw_features, logger)
    return node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data, eval_neg_edge_sampler, eval_metric_name


