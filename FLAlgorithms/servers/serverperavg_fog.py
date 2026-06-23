import torch
import os
import copy

from FLAlgorithms.users.userperavg_fog import UserPerAvg_Fog
from FLAlgorithms.servers.serverbase import Server
from utils.model_utils import read_data, read_user_data
import numpy as np

# Implementation for per-FedAvg Server

class PerAvg_Fog(Server):
    def __init__(self,device, dataset,algorithm, model, batch_size, learning_rate, beta, lamda, num_glob_iters,
                 local_epochs, optimizer, num_users,times):
        super().__init__(device, dataset,algorithm, model[0], batch_size, learning_rate, beta, lamda, num_glob_iters,
                         local_epochs, optimizer, num_users, times)

        # Initialize data for all  users
        data = read_data(dataset)
        total_users = len(data[0])
        for i in range(total_users):
            id, train , test = read_user_data(i, data, dataset)
            user = UserPerAvg_Fog(device, id, train, test, model, batch_size, learning_rate, beta, lamda, local_epochs, optimizer ,total_users , num_users)
            self.users.append(user)
            self.total_train_samples += user.train_samples
        print("Number of users / total users:",num_users, " / " ,total_users)
        print("Finished creating Local Per-Avg.")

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
            # send all parameter for users 
            self.send_parameters()

            # Evaluate gloal model on user for each interation
            print("Evaluate global model with one step update")
            print("")
            self.evaluate_one_step_fog()

            local_weights = []
            # choose several users to send back upated model to server
            self.selected_users = self.select_users(glob_iter,self.num_users)
            for user in self.selected_users:
                temp_weight = copy.deepcopy(list(user.train_s(self.local_epochs)))
                local_weights.append(temp_weight)
                

            local_weights = local_weights[-1:]+local_weights[:-1]
            
            for idx, user in enumerate(self.selected_users):
                for old_p, new_p in zip(user.model.parameters(), local_weights[idx]):
                    old_p.data = new_p.data.clone()

            for user in self.selected_users:
                user.train_q(1)


            self.aggregate_parameters()

        self.save_results()
        self.save_model()

    def test_fog(self, num_finetuning=1,num_test_iters=10):
        self.send_parameters()

        num_samples = []
        tot_correct = []

        for test_iter in range(num_test_iters):
            self.selected_users = self.select_users(test_iter, self.num_users)
            local_weights = []
            for user in self.selected_users:
                temp_weight = copy.deepcopy(list(user.train_s(num_finetuning)))
                local_weights.append(temp_weight)
            local_weights = local_weights[-1:]+local_weights[:-1]

            for idx, user in enumerate(self.selected_users):
                for old_p, new_p in zip(user.model.parameters(), local_weights[idx]):
                    old_p.data = new_p.data.clone()
                
            for c in self.selected_users:
                ct, ns = c.test()
                tot_correct.append(ct*1.0)
                num_samples.append(ns)
                ids = [c.id for c in self.users]
        print(sum(tot_correct)/sum(num_samples))
        return ids, num_samples, tot_correct
    
    def evaluate_one_step_fog(self, num_evl_iters=20):
        #num_evl_iters = min(num_evl_iters,)
        num_samples = []
        tot_correct = []
        

        num_samples_global = []
        tot_correct_global = []
        losses_global = []
        for evl_iter in range(num_evl_iters):
            
            self.selected_users = self.select_users(evl_iter,self.num_users)
            temp_weights = []
            for user in self.selected_users:
                user.clone_model_paramenter(user.model.parameters(), user.local_model)
                temp_weight = user.train_one_step()
                temp_weights.append(temp_weight)

            local_weights = temp_weights[-1:]+temp_weights[:-1]

            for idx, c in enumerate(self.selected_users):
                for old_p, new_p in zip(c.model.parameters(), local_weights[idx]):
                    old_p.data = new_p.data.clone()

            
                ct, ns = c.test()
                tot_correct.append(ct*1.0)
                num_samples.append(ns)

            
                ct, cl, ns = c.train_error_and_loss() 
                tot_correct_global.append(ct*1.0)
                num_samples_global.append(ns)
                losses_global.append(cl*1.0)

        ids = [c.id for c in self.users]

        stats = [ids, num_samples, tot_correct]      
        stats_train = [ids, num_samples_global, tot_correct_global, losses_global]      

        glob_acc = np.sum(stats[2])*1.0/np.sum(stats[1])
        train_acc = np.sum(stats_train[2])*1.0/np.sum(stats_train[1])
        # train_loss = np.dot(stats_train[3], stats_train[1])*1.0/np.sum(stats_train[1])
        train_loss = sum([x * y for (x, y) in zip(stats_train[1], stats_train[3])]).item() / np.sum(stats_train[1])
        self.rs_glob_acc_per.append(glob_acc)
        self.rs_train_acc_per.append(train_acc)
        self.rs_train_loss_per.append(train_loss)
        #print("stats_train[1]",stats_train[3][0])
        print("Average Personal Accurancy: ", glob_acc)
        print("Average Personal Trainning Accurancy: ", train_acc)
        print("Average Personal Trainning Loss: ",train_loss)