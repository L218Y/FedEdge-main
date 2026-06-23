import json
import numpy as np
import os
import pickle
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from tqdm import trange
import numpy as np
import random

IMAGE_SIZE = 28
IMAGE_PIXELS = IMAGE_SIZE * IMAGE_SIZE
NUM_CHANNELS = 1

IMAGE_SIZE_CIFAR = 32
NUM_CHANNELS_CIFAR = 3


def _dataset_files_exist(dataset):
    train_data_dir = os.path.join('data', dataset, 'data', 'train')
    test_data_dir = os.path.join('data', dataset, 'data', 'test')
    if not os.path.isdir(train_data_dir) or not os.path.isdir(test_data_dir):
        return False
    return any(f.endswith('.json') for f in os.listdir(train_data_dir)) and any(
        f.endswith('.json') for f in os.listdir(test_data_dir)
    )


def _write_json_dataset(dataset, train_data, test_data):
    train_data_dir = os.path.join('data', dataset, 'data', 'train')
    test_data_dir = os.path.join('data', dataset, 'data', 'test')
    os.makedirs(train_data_dir, exist_ok=True)
    os.makedirs(test_data_dir, exist_ok=True)

    with open(os.path.join(train_data_dir, 'all_data_0.json'), 'w') as outf:
        json.dump(train_data, outf)
    with open(os.path.join(test_data_dir, 'all_data_0.json'), 'w') as outf:
        json.dump(test_data, outf)


def _read_metrla_matrix():
    candidates = [
        os.path.join('data', 'METRLA', 'raw', 'metr-la.h5'),
        os.path.join('data', 'METRLA', 'raw', 'METR-LA.h5'),
        os.path.join('data', 'METRLA', 'raw', 'metr-la.csv'),
        os.path.join('data', 'METRLA', 'raw', 'METR-LA.csv'),
        os.path.join('data', 'METRLA', 'raw', 'metr-la.npy'),
        os.path.join('data', 'METRLA', 'raw', 'METR-LA.npy'),
        os.path.join('data', 'METRLA', 'raw', 'metr-la.npz'),
        os.path.join('data', 'METRLA', 'raw', 'METR-LA.npz'),
        os.path.join('data', 'METRLA', 'raw', 'metr-la.pkl'),
        os.path.join('data', 'METRLA', 'raw', 'METR-LA.pkl'),
    ]
    existing = [path for path in candidates if os.path.exists(path)]
    if not existing:
        raise FileNotFoundError(
            "METR-LA raw data was not found. Place metr-la.h5/csv/npy/npz/pkl under data/METRLA/raw/."
        )

    path = existing[0]
    ext = os.path.splitext(path)[1].lower()
    if ext == '.h5':
        import pandas as pd
        values = pd.read_hdf(path).values
    elif ext == '.csv':
        values = np.genfromtxt(path, delimiter=',')
        if np.isnan(values[0]).any():
            values = np.genfromtxt(path, delimiter=',', skip_header=1)
    elif ext == '.npy':
        values = np.load(path)
    elif ext == '.npz':
        loaded = np.load(path)
        key = 'data' if 'data' in loaded.files else loaded.files[0]
        values = loaded[key]
    elif ext == '.pkl':
        with open(path, 'rb') as inf:
            values = pickle.load(inf)
        if isinstance(values, dict):
            key = 'data' if 'data' in values else next(iter(values))
            values = values[key]
    else:
        raise ValueError("Unsupported METR-LA file extension: {}".format(ext))

    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 3:
        values = values[..., 0]
    if values.shape[0] < values.shape[1]:
        values = values.T
    values = np.where(np.isfinite(values), values, np.nan)
    col_means = np.nanmean(values, axis=0)
    global_mean = np.nanmean(values)
    col_means = np.where(np.isfinite(col_means), col_means, global_mean)
    missing = np.where(np.isnan(values))
    values[missing] = np.take(col_means, missing[1])
    return values


def _speed_to_class(speed):
    bins = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=np.float32)
    return int(np.digitize(speed, bins))


def generate_mnist_data(num_users=20, num_labels=2, train_ratio=0.75, seed=1):
    """Create the non-IID MNIST split used by the FedEdge paper.

    Each user receives samples from two labels. The ten labels are distributed
    cyclically across the users, so each label appears on multiple clients.
    """
    random.seed(seed)
    np.random.seed(seed)

    trainset = torchvision.datasets.MNIST(root='./data/raw', train=True, download=True)
    testset = torchvision.datasets.MNIST(root='./data/raw', train=False, download=True)
    images = torch.cat([trainset.data, testset.data], dim=0).numpy().astype(np.float32) / 255.0
    labels = torch.cat([trainset.targets, testset.targets], dim=0).numpy().astype(np.int64)

    label_indices = []
    for label in range(10):
        idx = np.where(labels == label)[0]
        np.random.shuffle(idx)
        label_indices.append(idx.tolist())

    user_labels = [[(user * num_labels + offset) % 10 for offset in range(num_labels)] for user in range(num_users)]
    users_per_label = {label: sum(label in labels_for_user for labels_for_user in user_labels) for label in range(10)}
    label_offsets = {label: 0 for label in range(10)}

    train_data = {'users': [], 'user_data': {}, 'num_samples': []}
    test_data = {'users': [], 'user_data': {}, 'num_samples': []}

    for user in range(num_users):
        uname = str(user)
        user_x, user_y = [], []
        for label in user_labels[user]:
            per_user = len(label_indices[label]) // users_per_label[label]
            start = label_offsets[label]
            end = start + per_user
            selected = label_indices[label][start:end]
            label_offsets[label] = end
            user_x.extend(images[selected].tolist())
            user_y.extend(labels[selected].tolist())

        combined = list(zip(user_x, user_y))
        random.shuffle(combined)
        user_x, user_y = zip(*combined)
        split = int(train_ratio * len(user_x))

        train_data['users'].append(uname)
        train_data['user_data'][uname] = {'x': list(user_x[:split]), 'y': list(user_y[:split])}
        train_data['num_samples'].append(split)

        test_data['users'].append(uname)
        test_data['user_data'][uname] = {'x': list(user_x[split:]), 'y': list(user_y[split:])}
        test_data['num_samples'].append(len(user_x) - split)

    _write_json_dataset('Mnist', train_data, test_data)
    return train_data['users'], [], train_data['user_data'], test_data['user_data']


def generate_omniglot_data(num_users=20, samples_per_user=80, train_ratio=0.75, seed=1):
    """Create a few-shot Omniglot split compatible with the MNIST models.

    The original paper mentions Omniglot as a possible personalized-learning
    benchmark but does not provide a split. This generator maps each user to a
    small set of character classes and relabels those classes into ten local
    labels so the existing classifiers can be reused without changing the
    server/client code.
    """
    random.seed(seed)
    np.random.seed(seed)

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    background = torchvision.datasets.Omniglot(root='./data/raw', background=True, download=True, transform=transform)
    evaluation = torchvision.datasets.Omniglot(root='./data/raw', background=False, download=True, transform=transform)
    records = list(background) + list(evaluation)

    by_class = {}
    for image, label in records:
        by_class.setdefault(int(label), []).append(image.squeeze(0).numpy().tolist())

    class_ids = sorted(by_class.keys())
    random.shuffle(class_ids)
    classes_per_user = max(2, min(10, len(class_ids) // num_users))

    train_data = {'users': [], 'user_data': {}, 'num_samples': []}
    test_data = {'users': [], 'user_data': {}, 'num_samples': []}

    for user in range(num_users):
        uname = str(user)
        chosen = class_ids[user * classes_per_user:(user + 1) * classes_per_user]
        user_x, user_y = [], []
        for local_label, class_id in enumerate(chosen):
            examples = by_class[class_id][:]
            random.shuffle(examples)
            take = max(1, samples_per_user // len(chosen))
            user_x.extend(examples[:take])
            user_y.extend([local_label % 10] * min(take, len(examples)))

        combined = list(zip(user_x, user_y))
        random.shuffle(combined)
        user_x, user_y = zip(*combined)
        split = int(train_ratio * len(user_x))

        train_data['users'].append(uname)
        train_data['user_data'][uname] = {'x': list(user_x[:split]), 'y': list(user_y[:split])}
        train_data['num_samples'].append(split)

        test_data['users'].append(uname)
        test_data['user_data'][uname] = {'x': list(user_x[split:]), 'y': list(user_y[split:])}
        test_data['num_samples'].append(len(user_x) - split)

    _write_json_dataset('Omniglot', train_data, test_data)
    return train_data['users'], [], train_data['user_data'], test_data['user_data']


def generate_traffic_data(num_users=20, samples_per_user=240, input_dim=60, num_classes=10, train_ratio=0.75, seed=1):
    """Generate a traffic-prediction surrogate dataset for classification.

    The manuscript placeholder does not identify a public traffic dataset or
    preprocessing protocol. This function creates reproducible traffic-like
    time-window features with rush-hour, periodicity, and client-specific
    heterogeneity so the code path exists without fabricating a real dataset.
    """
    rng = np.random.default_rng(seed)
    train_data = {'users': [], 'user_data': {}, 'num_samples': []}
    test_data = {'users': [], 'user_data': {}, 'num_samples': []}
    t = np.arange(input_dim)

    for user in range(num_users):
        uname = str(user)
        phase = 2 * np.pi * user / num_users
        amplitude = 0.7 + 0.03 * user
        baseline = 0.2 + 0.02 * (user % 5)
        user_x, user_y = [], []

        for sample in range(samples_per_user):
            hour = sample % 24
            day = (sample // 24) % 7
            morning_peak = np.exp(-((hour - 8) ** 2) / 10.0)
            evening_peak = np.exp(-((hour - 18) ** 2) / 10.0)
            weekly = 0.25 * np.sin(2 * np.pi * day / 7 + phase)
            trend = 0.001 * sample
            signal = baseline + amplitude * np.sin(2 * np.pi * t / 24 + phase)
            signal += 0.5 * morning_peak + 0.6 * evening_peak + weekly + trend
            signal += rng.normal(0, 0.08, size=input_dim)
            signal = (signal - signal.mean()) / (signal.std() + 1e-6)
            next_load = baseline + amplitude * np.sin(2 * np.pi * (hour + 1) / 24 + phase)
            next_load += 0.5 * morning_peak + 0.6 * evening_peak + weekly + trend
            label = int(np.clip(np.floor((next_load + 1.5) / 3.0 * num_classes), 0, num_classes - 1))
            user_x.append(signal.astype(np.float32).tolist())
            user_y.append(label)

        split = int(train_ratio * samples_per_user)
        train_data['users'].append(uname)
        train_data['user_data'][uname] = {'x': user_x[:split], 'y': user_y[:split]}
        train_data['num_samples'].append(split)

        test_data['users'].append(uname)
        test_data['user_data'][uname] = {'x': user_x[split:], 'y': user_y[split:]}
        test_data['num_samples'].append(samples_per_user - split)

    _write_json_dataset('TrafficSynthetic', train_data, test_data)
    return train_data['users'], [], train_data['user_data'], test_data['user_data']


def generate_metrla_data(num_users=20, history_steps=12, horizon=3, input_dim=60, train_ratio=0.7,
                         sample_stride=3, max_samples_per_user=6000, seed=1):
    """Create a real METR-LA traffic-state classification split.

    Raw METR-LA is a multivariate 5-minute speed matrix. This adapter treats
    sensors as federated clients, uses past speed windows plus time features as
    inputs, and discretizes the future speed into ten traffic-state classes.
    """
    random.seed(seed)
    np.random.seed(seed)

    values = _read_metrla_matrix()
    num_steps, num_sensors = values.shape
    selected_sensors = list(range(min(num_users, num_sensors)))
    train_data = {'users': [], 'user_data': {}, 'num_samples': []}
    test_data = {'users': [], 'user_data': {}, 'num_samples': []}

    for sensor in selected_sensors:
        series = values[:, sensor].astype(np.float32)
        mean = float(np.mean(series))
        std = float(np.std(series) + 1e-6)
        user_x, user_y = [], []
        for t in range(history_steps, num_steps - horizon, sample_stride):
            window = (series[t - history_steps:t] - mean) / std
            tod = (t % 288) / 288.0
            dow = ((t // 288) % 7) / 7.0
            features = np.concatenate([
                window,
                np.sin(2 * np.pi * tod)[None],
                np.cos(2 * np.pi * tod)[None],
                np.sin(2 * np.pi * dow)[None],
                np.cos(2 * np.pi * dow)[None],
            ])
            if features.shape[0] < input_dim:
                features = np.pad(features, (0, input_dim - features.shape[0]), mode='constant')
            else:
                features = features[:input_dim]
            target_speed = float(series[t + horizon])
            user_x.append(features.astype(np.float32).tolist())
            user_y.append(_speed_to_class(target_speed))

        if max_samples_per_user and len(user_x) > max_samples_per_user:
            user_x = user_x[:max_samples_per_user]
            user_y = user_y[:max_samples_per_user]

        split = int(train_ratio * len(user_x))
        uname = str(sensor)
        train_data['users'].append(uname)
        train_data['user_data'][uname] = {'x': user_x[:split], 'y': user_y[:split]}
        train_data['num_samples'].append(split)

        test_data['users'].append(uname)
        test_data['user_data'][uname] = {'x': user_x[split:], 'y': user_y[split:]}
        test_data['num_samples'].append(len(user_x) - split)

    _write_json_dataset('METRLA', train_data, test_data)
    return train_data['users'], [], train_data['user_data'], test_data['user_data']

def suffer_data(data):
    data_x = data['x']
    data_y = data['y']
        # randomly shuffle data
    np.random.seed(100)
    rng_state = np.random.get_state()
    np.random.shuffle(data_x)
    np.random.set_state(rng_state)
    np.random.shuffle(data_y)
    return (data_x, data_y)
    
def batch_data(data, batch_size):
    '''
    data is a dict := {'x': [numpy array], 'y': [numpy array]} (on one client)
    returns x, y, which are both numpy array of length: batch_size
    '''
    data_x = data['x']
    data_y = data['y']

    # randomly shuffle data
    np.random.seed(100)
    rng_state = np.random.get_state()
    np.random.shuffle(data_x)
    np.random.set_state(rng_state)
    np.random.shuffle(data_y)

    # loop through mini-batches
    for i in range(0, len(data_x), batch_size):
        batched_x = data_x[i:i+batch_size]
        batched_y = data_y[i:i+batch_size]
        yield (batched_x, batched_y)


def get_random_batch_sample(data_x, data_y, batch_size):
    num_parts = len(data_x)//batch_size + 1
    if(len(data_x) > batch_size):
        batch_idx = np.random.choice(list(range(num_parts +1)))
        sample_index = batch_idx*batch_size
        if(sample_index + batch_size > len(data_x)):
            return (data_x[sample_index:], data_y[sample_index:])
        else:
            return (data_x[sample_index: sample_index+batch_size], data_y[sample_index: sample_index+batch_size])
    else:
        return (data_x,data_y)


def get_batch_sample(data, batch_size):
    data_x = data['x']
    data_y = data['y']

    np.random.seed(100)
    rng_state = np.random.get_state()
    np.random.shuffle(data_x)
    np.random.set_state(rng_state)
    np.random.shuffle(data_y)

    batched_x = data_x[0:batch_size]
    batched_y = data_y[0:batch_size]
    return (batched_x, batched_y)

def read_cifa_data():
    transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False,download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=len(trainset.data),shuffle=False)
    testloader = torch.utils.data.DataLoader(testset, batch_size=len(testset.data),shuffle=False)

    for _, train_data in enumerate(trainloader,0):
        trainset.data, trainset.targets = train_data
    for _, train_data in enumerate(testloader,0):
        testset.data, testset.targets = train_data

    random.seed(1)
    np.random.seed(1)
    NUM_USERS = 20 # should be muitiple of 10
    NUM_LABELS = 3
    # Setup directory for train/test data
    train_path = './data/train/cifa_train_100.json'
    test_path = './data/test/cifa_test_100.json'
    dir_path = os.path.dirname(train_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    dir_path = os.path.dirname(test_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    cifa_data_image = []
    cifa_data_label = []

    cifa_data_image.extend(trainset.data.cpu().detach().numpy())
    cifa_data_image.extend(testset.data.cpu().detach().numpy())
    cifa_data_label.extend(trainset.targets.cpu().detach().numpy())
    cifa_data_label.extend(testset.targets.cpu().detach().numpy())
    cifa_data_image = np.array(cifa_data_image)
    cifa_data_label = np.array(cifa_data_label)

    cifa_data = []
    for i in trange(10):
        idx = cifa_data_label==i
        cifa_data.append(cifa_data_image[idx])


    print("\nNumb samples of each label:\n", [len(v) for v in cifa_data])
    users_lables = []

    ###### CREATE USER DATA SPLIT #######
    # Assign 100 samples to each user
    X = [[] for _ in range(NUM_USERS)]
    y = [[] for _ in range(NUM_USERS)]
    idx = np.zeros(10, dtype=np.int64)
    for user in range(NUM_USERS):
        for j in range(NUM_LABELS):  # 3 labels for each users
            #l = (2*user+j)%10
            l = (user + j) % 10
            print("L:", l)
            X[user] += cifa_data[l][idx[l]:idx[l]+10].tolist()
            y[user] += (l*np.ones(10)).tolist()
            idx[l] += 10

    print("IDX1:", idx)  # counting samples for each labels

    # Assign remaining sample by power law
    user = 0
    props = np.random.lognormal(
        0, 2., (10, NUM_USERS, NUM_LABELS))  # last 5 is 5 labels
    props = np.array([[[len(v)-NUM_USERS]] for v in cifa_data]) * \
        props/np.sum(props, (1, 2), keepdims=True)
    # print("here:",props/np.sum(props,(1,2), keepdims=True))
    #props = np.array([[[len(v)-100]] for v in mnist_data]) * \
    #    props/np.sum(props, (1, 2), keepdims=True)
    #idx = 1000*np.ones(10, dtype=np.int64)
    # print("here2:",props)
    for user in trange(NUM_USERS):
        for j in range(NUM_LABELS):  # 4 labels for each users
            # l = (2*user+j)%10
            l = (user + j) % 10
            num_samples = int(props[l, user//int(NUM_USERS/10), j])
            numran1 = random.randint(300, 600)
            num_samples = (num_samples)  + numran1 #+ 200
            if(NUM_USERS <= 20): 
                num_samples = num_samples * 2
            if idx[l] + num_samples < len(cifa_data[l]):
                X[user] += cifa_data[l][idx[l]:idx[l]+num_samples].tolist()
                y[user] += (l*np.ones(num_samples)).tolist()
                idx[l] += num_samples
                print("check len os user:", user, j,
                    "len data", len(X[user]), num_samples)

    print("IDX2:", idx) # counting samples for each labels

    # Create data structure
    train_data = {'users': [], 'user_data':{}, 'num_samples':[]}
    test_data = {'users': [], 'user_data':{}, 'num_samples':[]}

    # Setup 5 users
    # for i in trange(5, ncols=120):
    for i in range(NUM_USERS):
        uname = i
        combined = list(zip(X[i], y[i]))
        random.shuffle(combined)
        X[i][:], y[i][:] = zip(*combined)

        num_samples = len(X[i])
        train_len = int(0.75*num_samples)
        test_len = num_samples - train_len

        #X_train, X_test, y_train, y_test = train_test_split(X[i], y[i], train_size=0.75, stratify=y[i])\
        
        test_data['users'].append(uname)
        test_data["user_data"][uname] =  {'x': X[i][:test_len], 'y': y[i][:test_len]} 
        test_data['num_samples'].append(test_len)

        train_data["user_data"][uname] =  {'x': X[i][test_len:], 'y': y[i][test_len:]}
        train_data['users'].append(uname)
        train_data['num_samples'].append(train_len)
        
        
    # random.seed(1)
    # np.random.seed(1)
    # NUM_USERS = 1 # should be muitiple of 10
    # NUM_LABELS = 10
    # # Setup directory for train/test data
    # cifa_data_image = []
    # cifa_data_label = []

    # cifa_data_image.extend(trainset.data.cpu().detach().numpy())
    # cifa_data_label.extend(trainset.targets.cpu().detach().numpy())

    # cifa_data_image = np.array(cifa_data_image)
    # cifa_data_label = np.array(cifa_data_label)

    # # Create data structure
    # train_data = {'users': [], 'user_data':{}, 'num_samples':[]}

    # # Setup 5 users
    # # for i in trange(5, ncols=120):
    # for i in range(NUM_USERS):
    #     uname = 'f_{0:05d}'.format(i)
    #     train_data['users'].append(uname) 
    #     train_data['user_data'][uname] = {'x': cifa_data_image.tolist(), 'y': cifa_data_label.tolist()}
    #     train_data['num_samples'].append(len(cifa_data_image))

    # #-----------------------------------TEst -------------------------------------#
    # cifa_data_image_test = []
    # cifa_data_label_test = []
    # cifa_data_image_test.extend(testset.data.cpu().detach().numpy())
    # cifa_data_label_test.extend(testset.targets.cpu().detach().numpy())
    # cifa_data_image_test = np.array(cifa_data_image_test)
    # cifa_data_label_test = np.array(cifa_data_label_test)

    # cifa_data = []

    # # Create data structure
    # test_data = {'users': [], 'user_data':{}, 'num_samples':[]}
    
    # for i in range(NUM_USERS):
    #     num_samples = len(cifa_data_image_test)
    #     test_data['users'].append(uname) 
    #     test_data['user_data'][uname] = {'x': cifa_data_image_test.tolist(), 'y': cifa_data_label_test.tolist()}
    #     test_data['num_samples'].append(num_samples)

    return train_data['users'], [], train_data['user_data'], test_data['user_data']

def read_data(dataset):
    '''parses data in given train and test data directories

    assumes:
    - the data in the input directories are .json files with 
        keys 'users' and 'user_data'
    - the set of train set users is the same as the set of test set users

    Return:
        clients: list of client ids
        groups: list of group ids; empty list if none found
        train_data: dictionary of train data
        test_data: dictionary of test data
    '''

    if(dataset == "Mnist" and not _dataset_files_exist(dataset)):
        print("MNIST JSON split was not found. Generating the FedEdge non-IID split under ./data/Mnist/data/.")
        return generate_mnist_data()

    if(dataset == "Omniglot" and not _dataset_files_exist(dataset)):
        print("Omniglot JSON split was not found. Generating a FedEdge few-shot split under ./data/Omniglot/data/.")
        return generate_omniglot_data()

    if(dataset == "TrafficSynthetic" and not _dataset_files_exist(dataset)):
        print("Synthetic traffic JSON split was not found. Generating a reproducible surrogate under ./data/TrafficSynthetic/data/.")
        return generate_traffic_data()

    if(dataset == "METRLA" and not _dataset_files_exist(dataset)):
        print("METR-LA JSON split was not found. Generating a real traffic split under ./data/METRLA/data/.")
        return generate_metrla_data()

    if(dataset == "Cifar10"):
        clients, groups, train_data, test_data = read_cifa_data()
        return clients, groups, train_data, test_data

    train_data_dir = os.path.join('data',dataset,'data', 'train')
    test_data_dir = os.path.join('data',dataset,'data', 'test')
    clients = []
    groups = []
    train_data = {}
    test_data = {}

    train_files = os.listdir(train_data_dir)
    train_files = [f for f in train_files if f.endswith('.json')]
    for f in train_files:
        file_path = os.path.join(train_data_dir, f)
        with open(file_path, 'r') as inf:
            cdata = json.load(inf)
        clients.extend(cdata['users'])
        if 'hierarchies' in cdata:
            groups.extend(cdata['hierarchies'])
        train_data.update(cdata['user_data'])

    test_files = os.listdir(test_data_dir)
    test_files = [f for f in test_files if f.endswith('.json')]
    for f in test_files:
        file_path = os.path.join(test_data_dir, f)
        with open(file_path, 'r') as inf:
            cdata = json.load(inf)
        test_data.update(cdata['user_data'])

    clients = list(sorted(train_data.keys()))

    return clients, groups, train_data, test_data

def read_user_data(index,data,dataset):
    id = data[0][index]
    train_data = data[2][id]
    test_data = data[3][id]
    X_train, y_train, X_test, y_test = train_data['x'], train_data['y'], test_data['x'], test_data['y']
    if(dataset == "Mnist" or dataset == "Omniglot"):
        X_train, y_train, X_test, y_test = train_data['x'], train_data['y'], test_data['x'], test_data['y']
        X_train = torch.Tensor(X_train).view(-1, NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE).type(torch.float32)
        y_train = torch.Tensor(y_train).type(torch.int64)
        X_test = torch.Tensor(X_test).view(-1, NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE).type(torch.float32)
        y_test = torch.Tensor(y_test).type(torch.int64)
    elif(dataset == "Cifar10"):
        X_train, y_train, X_test, y_test = train_data['x'], train_data['y'], test_data['x'], test_data['y']
        X_train = torch.Tensor(X_train).view(-1, NUM_CHANNELS_CIFAR, IMAGE_SIZE_CIFAR, IMAGE_SIZE_CIFAR).type(torch.float32)
        y_train = torch.Tensor(y_train).type(torch.int64)
        X_test = torch.Tensor(X_test).view(-1, NUM_CHANNELS_CIFAR, IMAGE_SIZE_CIFAR, IMAGE_SIZE_CIFAR).type(torch.float32)
        y_test = torch.Tensor(y_test).type(torch.int64)
    else:
        X_train = torch.Tensor(X_train).type(torch.float32)
        y_train = torch.Tensor(y_train).type(torch.int64)
        X_test = torch.Tensor(X_test).type(torch.float32)
        y_test = torch.Tensor(y_test).type(torch.int64)
    
    train_data = [(x, y) for x, y in zip(X_train, y_train)]
    test_data = [(x, y) for x, y in zip(X_test, y_test)]
    return id, train_data, test_data

class Metrics(object):
    def __init__(self, clients, params):
        self.params = params
        num_rounds = params['num_rounds']
        self.bytes_written = {c.id: [0] * num_rounds for c in clients}
        self.client_computations = {c.id: [0] * num_rounds for c in clients}
        self.bytes_read = {c.id: [0] * num_rounds for c in clients}
        self.accuracies = []
        self.train_accuracies = []

    def update(self, rnd, cid, stats):
        bytes_w, comp, bytes_r = stats
        self.bytes_written[cid][rnd] += bytes_w
        self.client_computations[cid][rnd] += comp
        self.bytes_read[cid][rnd] += bytes_r

    def write(self):
        metrics = {}
        metrics['dataset'] = self.params['dataset']
        metrics['num_rounds'] = self.params['num_rounds']
        metrics['eval_every'] = self.params['eval_every']
        metrics['learning_rate'] = self.params['learning_rate']
        metrics['mu'] = self.params['mu']
        metrics['num_epochs'] = self.params['num_epochs']
        metrics['batch_size'] = self.params['batch_size']
        metrics['accuracies'] = self.accuracies
        metrics['train_accuracies'] = self.train_accuracies
        metrics['client_computations'] = self.client_computations
        metrics['bytes_written'] = self.bytes_written
        metrics['bytes_read'] = self.bytes_read
        metrics_dir = os.path.join('out', self.params['dataset'], 'metrics_{}_{}_{}_{}_{}.json'.format(
            self.params['seed'], self.params['optimizer'], self.params['learning_rate'], self.params['num_epochs'], self.params['mu']))
        #os.mkdir(os.path.join('out', self.params['dataset']))
        if not os.path.exists('out'):
            os.mkdir('out')
        if not os.path.exists(os.path.join('out', self.params['dataset'])):
            os.mkdir(os.path.join('out', self.params['dataset']))
        with open(metrics_dir, 'w') as ouf:
            json.dump(metrics, ouf)