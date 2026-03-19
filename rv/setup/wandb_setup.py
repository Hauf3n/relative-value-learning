import wandb

###############
# wandb sweep #
###############      
def get_wandb_sweep_config():

    sweep_config = {

        'method': 'grid', # bayes, grid

        'metric': {
            'name': 'episode_return',
            'goal': 'maximize'
        },

        'parameters': {
             
            #'seed': {'values': [42]},

            'environment': {'values': ['Pong-v5', 'Breakout-v5', 'Gopher-v5', 'Seaquest-v5', 'MsPacman-v5', 'Qbert-v5', 'Riverraid-v5', 'Robotank-v5']},
            
            #'environment': {'values': ['Gopher-v5', 'Seaquest-v5', 'MsPacman-v5', 'Alien-v5', 'Amidar-v5', 'Assault-v5', 
            #                        'Asterix-v5', 'Asteroids-v5',
            #                        'Atlantis-v5', 'BankHeist-v5', 'BattleZone-v5', 'BeamRider-v5', 'Bowling-v5',
            #                        'Boxing-v5', 'Breakout-v5', 'Centipede-v5', 'ChopperCommand-v5', 'CrazyClimber-v5',
            #                        'DemonAttack-v5', 'DoubleDunk-v5', 'Enduro-v5', 'FishingDerby-v5', 'Freeway-v5',
            #                        'Frostbite-v5', 'Gravitar-v5', 'IceHockey-v5', 'Jamesbond-v5',
            #                        'Kangaroo-v5', 'Krull-v5', 'KungFuMaster-v5', 'MontezumaRevenge-v5', 
            #                       'NameThisGame-v5', 'Pitfall-v5', 'Pong-v5', 'PrivateEye-v5', 'Qbert-v5',
            #                        'Riverraid-v5', 'RoadRunner-v5', 'Robotank-v5',  'SpaceInvaders-v5',
            #                        'StarGunner-v5', 'Tennis-v5', 'TimePilot-v5', 'Tutankham-v5', 'UpNDown-v5',
            #                        'Venture-v5', 'VideoPinball-v5', 'WizardOfWor-v5', 'Zaxxon-v5']
            #                },
            
        }                       
    }

    return sweep_config

#################
# wandb metrics #
#################
def set_wandb_metrics():
    global wandb_x

    # format:
    # x-axis (step_metric, "") 
    # y-axis (name, step_metric)    

    ### put metrics here ###
    metrics = [

        # x-axis values
        ("env_steps",""),

        # y-axis with specific x-axis
        ("env_steps","score"),
    ]

    for metric, step_metric in metrics:
        if step_metric == "":
            wandb.define_metric(metric)
            wandb_x.add_step_metric(metric)
        else:
            wandb.define_metric(metric, step_metric=step_metric)

########################
# step metrics tracker #
########################
class WandbX:
    def __init__(self):
        self.wandb_x = {}

    def reset(self):
        self.wandb_x = {}

    def add_step_metric(self, metric_name, start_value = 0):

        if metric_name not in self.wandb_x.keys():
            self.wandb_x[metric_name] = start_value

    def set_step_metric(self, metric_name, value):
        if metric_name not in self.wandb_x.keys():
            raise ValueError(f"Metric {metric_name} not defined")
        self.wandb_x[metric_name] = value

    def inc_step_metric(self, metric_name, increment = 1):
        if metric_name not in self.wandb_x.keys():
            raise ValueError(f"Metric {metric_name} not defined")
        
        self.wandb_x[metric_name] += increment
        
    def get_step_metric(self, metric_name):
        if metric_name not in self.wandb_x.keys():
            raise ValueError(f"Metric {metric_name} not defined")
        
        return self.wandb_x[metric_name]
    
    def inc_and_get_step_metric(self, metric_name, increment = 1):
        if metric_name not in self.wandb_x.keys():
            raise ValueError(f"Metric {metric_name} not defined")
        
        self.wandb_x[metric_name] += increment
        return self.wandb_x[metric_name]
    
wandb_x = WandbX()

####################
# initialize wandb #
####################
def initialize_wandb(args):
    if args.wandb_hyperparameter_search and args.wandb:
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity)
    else:
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity, 
                   mode="disabled" if not args.wandb else "online", reinit=True)
    
    set_wandb_metrics()
