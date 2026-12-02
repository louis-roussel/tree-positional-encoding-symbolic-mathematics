from envs.SymbolicIntegration.env import SymbolicIntegrationEnv

def get_env(params):
    envs = {
        "SymbolicIntegration": SymbolicIntegrationEnv
    }
    assert params.env_name 
    env = envs[params.env_name] 
    return env(params)