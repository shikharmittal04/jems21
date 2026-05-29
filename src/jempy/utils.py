import os

def print_banner():
    banner = """\n\033[94m
         ██╗███████╗███╗   ███╗██████╗ ██╗   ██╗
         ██║██╔════╝████╗ ████║██╔══██╗╚██╗ ██╔╝
         ██║█████╗  ██╔████╔██║██████╔╝ ╚████╔╝ 
    ██   ██║██╔══╝  ██║╚██╔╝██║██╔═══╝   ╚██╔╝  
    ╚█████╔╝███████╗██║ ╚═╝ ██║██║        ██║   
     ╚════╝ ╚══════╝╚═╝     ╚═╝╚═╝        ╚═╝   
     Copyright (c) 2026, Shikhar Mittal. All rights reserved.
     \033[00m\n"""
    print(banner)
    return None


def write_summary(cfg, PEV, stats, timing):
    '''
    Given the elapsed time of the code execution write the main summary of the run.
    '''
    sumfile = os.path.join(cfg['filepath'], "summary.txt")
     
    myfile = open(sumfile, "w")
    myfile.write("""\n         ██╗███████╗███╗   ███╗██████╗ ██╗   ██╗
         ██║██╔════╝████╗ ████║██╔══██╗╚██╗ ██╔╝
         ██║█████╗  ██╔████╔██║██████╔╝ ╚████╔╝ 
    ██   ██║██╔══╝  ██║╚██╔╝██║██╔═══╝   ╚██╔╝  
    ╚█████╔╝███████╗██║ ╚═╝ ██║██║        ██║   
     ╚════╝ ╚══════╝╚═╝     ╚═╝╚═╝        ╚═╝   
     Copyright (c) 2026, Shikhar Mittal. All rights reserved.
     \033[00m\n""")

    myfile.write('\n------------------------------\n')
    myfile.write('Configuration:\n')
    for key, value in cfg.items():
        myfile.write(f'{key}: {value}\n')
    myfile.write('\nExplained Variance: {:.2f}%\n'.format(PEV))
    myfile.write('\nTotal time: {}'.format(timing['total']))
    myfile.write('\nFirst epoch: {}'.format(timing['first_epoch']))
    myfile.write('\nPer epoch(Steady): {}'.format(timing['steady_state_per_epoch']))
    myfile.write('\n\nTest-set per-sample RMSE (mK):')
    myfile.write('\n  mean = {:.4g}'.format(stats['mean']))
    myfile.write('\n  95th = {:.4g}'.format(stats['p95']))
    myfile.write('\n  max  = {:.4g}'.format(stats['max']))
    myfile.write('\n')
    return None