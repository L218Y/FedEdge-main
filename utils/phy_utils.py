import numpy as np
import math


Bandwidth = math.pow(10,6) # Hz
Noise = math.pow(10, -13) # (mW)-100 dbm
PowerTran = 0.1  # 100mW
o = 1 

def uplink_latency(l_a, size_packege=100):
    dist  = np.linalg.norm(l_a)
    g = o * math.pow(dist,-2)
    SINR = PowerTran*g/(Noise)
    channel_capcity = Bandwidth* math.log2(1 + SINR)
    latency = size_packege/channel_capcity
    return latency

def D2D_latency(dist, size_packege=100):
    dist  = np.linalg.norm(dist)
    g = o * math.pow(dist,-2)
    SINR = PowerTran*g/(Noise)
    channel_capcity = Bandwidth* math.log2(1 + SINR)
    latency = size_packege/channel_capcity
    return latency