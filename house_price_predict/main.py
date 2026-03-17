# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import torch
# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

train_data = pd.read_csv("/kaggle/input/competitions/house-prices-advanced-regression-techniques/train.csv")
test_data = pd.read_csv("/kaggle/input/competitions/house-prices-advanced-regression-techniques/test.csv")

train_data.head(10)
test_data.head(10)

train_columns = train_data.columns
test_columns = test_data.columns

columns_diff = list(set(train_columns) - set(test_columns))

print(columns_diff)

['SalePrice']

all_features = pd.concat( \
    (train_data.iloc[:, 1:-1], test_data.iloc[:, 1:]))

numeric_features_idx = \
    all_features.dtypes[all_features.dtypes != 'object'].index
all_features[numeric_features_idx] = \
    all_features[numeric_features_idx].apply(
        lambda x: (x - x.mean()) / (x.std())
    )

all_features[numeric_features_idx] = all_features[numeric_features_idx].fillna(0)

all_features = pd.get_dummies(all_features, dummy_na = True)
# get_dummies: It turns text columns
# (like "Male"/"Female", "Red"/"Blue")
# into numeric 0/1 columns so models can use them
all_features = all_features.astype(np.float64)  # ✅ CORRECT


n_train = train_data.shape[0] # get train data numbers
train_features = \
    torch.tensor(all_features[:n_train].values, \
                 dtype = torch.float32)
test_features = \
    torch.tensor(all_features[n_train:].values, \
                 dtype = torch.float32)
train_labels = \
    torch.tensor(train_data.SalePrice.values.reshape(-1, 1),
                 dtype = torch.float32)
# The -1 means: "automatically figure out the number of rows"

begin train

import torch.nn as nn

loss = nn.MSELoss()
in_features = train_features.shape[1]
# two dims, the first one is feature
# the second one is data


def get_net():
    return nn.Sequential(nn.Linear(in_features, 1))

def log_rmse(net, features, labels):
    clipped_preds = torch.clamp(net(features), 1, float('inf'))
    rmse = torch.sqrt(loss(torch.log(clipped_preds),
                           torch.log(labels)))
    return rmse.item()

def load_array(train_features, train_labels, batch_size):
    dataset = torch.utils.data \
        .TensorDataset(train_features,
                       train_labels)

    data_loader = torch.utils.data \
        .DataLoader(dataset,
                    batch_size=64,
                    shuffle=True)

    return data_loader

def train(net,
          train_features, train_labels,
          test_features, test_labels,
          num_epochs, learning_rate, weight_decay,
          batch_size):

    train_ls, test_ls = [], []
    train_iter = load_array(
        train_features, train_labels, batch_size)
    optimzier = torch \
        .optim.Adam(net.parameters(),
                    lr = learning_rate,
                    weight_decay = weight_decay)

    for epoch in range(num_epochs):
        for X, y in train_iter:
            # print(f"X shape: {X.shape}")
            # print(f"y shape: {y.shape}")
            optimzier.zero_grad()
            l = loss(net(X), y)
            l.backward()
            optimzier.step()
        train_ls.append(
            log_rmse(net, train_features, train_labels)
        )

        if test_labels is not None:
            test_ls.append(
                log_rmse(net, test_features, test_labels)
            )
    return train_ls, test_ls


def get_k_fold_data(k, i, X, y):
    if k < 1:
        raise "k must great than 1"

    single_fold_size = X.shape[0] // k

    x_train, y_train = None, None
    x_valid, y_valid = None, None
    for j in range(k):
        idx = slice(j * single_fold_size,
                    (j + 1) * single_fold_size)

        if i == j: # we need ith fold as a data
            x_valid = X[idx, :]
            y_valid = y[idx]

        elif x_train == None and y_train == None:
            x_train = X[idx, :]
            y_train = y[idx]

        else:
            x_train = torch.cat([x_train, X[idx, :]], 0)
            y_train = torch.cat([y_train, y[idx]], 0)

    return x_train, y_train, x_valid, y_valid


def k_fold_train(k, net,
                 x_train, y_train,
                 num_epochs, lr, weight_decay, batch_size):
    train_loss_sum, valid_loss_sum = 0, 0

    for i in range(k):
        x_train, y_train, x_valid, y_valid = \
            get_k_fold_data(k, i, x_train, y_train)

        train_loss, valid_loss = \
            train(net,
                  x_train, y_train, x_valid, y_valid,
                  num_epochs, lr, weight_decay,
                  batch_size)

        train_loss_sum += train_loss[-1]
        valid_loss_sum += valid_loss[-1]
        print(f"fold: {i} in {k}, train loss rmse:"
              f"{float(train_loss[-1]):f},"
              f"valid loss rmse: {float(valid_loss[-1]):f}")

    return train_loss_sum / k, valid_loss_sum / k


# k, num_epochs, lr, weight_decay, batch_size = 5, 100, 5, 0, 64
# k_fold_train(k, get_net(),
#              train_features, train_labels,
#              num_epochs, lr, weight_decay, batch_size)

def train_and_pred(k,
                   num_epochs, lr,
                   weight_decay, batch_size,
                   train_features, train_labels,
                   test_features, test_data):
    net = get_net()

    k_fold_train(k, net,
                 train_features, train_labels,
                 num_epochs, lr, weight_decay, batch_size)
    data_pred_labels = net(test_features)
    test_data['SalePrice'] = pd.Series(
        data_pred_labels.squeeze()
        .detach().cpu().numpy())
    submission = pd.concat(
        [test_data['Id'], test_data['SalePrice']],
        axis = 1)
    submission.to_csv('/kaggle/working/submission.csv', index=False)

k, num_epochs, lr, weight_decay, batch_size = \
    5, 100, 5, 0, 64
train_and_pred(k, num_epochs, lr, weight_decay, batch_size,
               train_features, train_labels,
               test_features, test_data)

