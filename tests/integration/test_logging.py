"""
Make sure that the Progress works
"""
import time
from hiphive.io.logging import set_config, Progress

n_iters = 100
seconds = 4

# without continuous
bar = Progress(n_iters)
for i in range(n_iters):
    bar.tick()
bar.close()


# with continuous
set_config(continuous=True)
bar = Progress(n_iters)
for i in range(n_iters):
    time.sleep(seconds/n_iters)
    bar.tick()
bar.close()
