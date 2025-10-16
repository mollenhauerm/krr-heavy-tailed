import matplotlib as mpl
import matplotlib.pyplot as plt

from cycler import cycler

def set_plot_style():

    mpl.rcParams['text.usetex'] = True
    #plt.rcParams["figure.figsize"] = [16, 9]
    plt.rcParams["figure.autolayout"] = True

    plt.style.use("bmh")
    # Set the rcParams with color or linestyle
    #plt.rc('axes', prop_cycle=(cycler('color', ['r', 'g', 'b', 'y']) +
    #cycler('linestyle', [':', '-.', '--', '.'])))

    #plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.family"] = "serif"

    SMALL_SIZE = 8
    MEDIUM_SIZE = 14
    BIGGER_SIZE = 18

    plt.rc('font', size=MEDIUM_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
    plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('legend', fontsize=MEDIUM_SIZE)    # legend fontsize
    plt.rc('legend', title_fontsize=MEDIUM_SIZE)    # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

