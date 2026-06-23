from utils.phy_utils import uplink_latency, D2D_latency
import torch
import os

from FLAlgorithms.users.useravg_fog import UserAVG_Fog
from FLAlgorithms.servers.serverbase import Server
from utils.model_utils import read_data, read_user_data
import numpy as np

# Implementation for FedAvg Server

class FedAvg_Fog(Server):
    def __init__(self, device, dataset,algorithm, model, batch_size, learning_rate, beta, lamda, num_glob_iters,
                 local_epochs, optimizer, num_users, times):
        super().__init__(device, dataset,algorithm, model[0], batch_size, learning_rate, beta, lamda, num_glob_iters,
                         local_epochs, optimizer, num_users, times)

        # Initialize data for all  users
        data = read_data(dataset)
        total_users = len(data[0])
        for i in range(total_users):
            id, train , test = read_user_data(i, data, dataset)
            user = UserAVG_Fog(device, id, train, test, model, batch_size, learning_rate,beta,lamda, local_epochs, i, optimizer)
            self.users.append(user)
            self.total_train_samples += user.train_samples
            
        print("Number of users / total users:",num_users, " / " ,total_users)
        print("Finished creating FedAvg_Fog server.")

    def send_grads(self):
        assert (self.users is not None and len(self.users) > 0)
        grads = []
        for param in self.model.parameters():
            if param.grad is None:
                grads.append(torch.zeros_like(param.data))
            else:
                grads.append(param.grad)
        for user in self.users:
            user.set_grads(grads)

    def train(self):
        loss = []
        for glob_iter in range(self.num_glob_iters):
            print("-------------Round number: ",glob_iter, " -------------")
            #loss_ = 0
            self.send_parameters()

            # Evaluate model each interation
            self.evaluate()

            
            locations = []
            self.selected_users = self.select_users(glob_iter,self.num_users)
            current_latency = self.total_latency
            for user in self.selected_users:
                user.train(self.local_epochs) #* user.train_samples

                # add to cal the latency
                
                locations.append(user.location)
            dist_D2D = [(j-i) for (i,j) in zip(locations[:-1],locations[1:])]
            dist_uplink = locations[:-1]
            for i in range(len(dist_D2D)):
                self.total_latency += min(D2D_latency(dist_D2D[i]), uplink_latency(dist_uplink[i]))
                
            self.total_latency += uplink_latency(locations[-1])
            self.global_latency.append(self.total_latency)

            
            print(self.total_latency-current_latency)
            if self.total_latency-current_latency > self.latency_threshold:
                continue
            self.aggregate_parameters()
            #loss_ /= self.total_train_samples
            #loss.append(loss_)
            #print(loss_)
        #print(loss)
        self.save_results()
        self.save_model()