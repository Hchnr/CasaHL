"""Route a public instruction once per episode, without task IDs or seed access."""
from . import button, cabinet, closing, drawer, faucet, fridge, kettle, mixer, plating, rack, stove
from .agent import CodePolicy


class KitchenPolicy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = None
        self.command = None

    @property
    def skill(self):
        return self.active.skill

    @property
    def error(self):
        return self.active.error if self.active else None

    def diagnostics(self):
        if self.active is None:
            return {}
        return {**self.active.diagnostics(), 'controller': type(self.active).__name__}

    def act(self, observation):
        command = observation['command']
        if self.active is None:
            self.command = command
            for supports, factory in ((closing.supports, closing.ClosingPolicy),
                                      (kettle.supports, kettle.KettlePolicy),
                                      (mixer.supports, mixer.MixerPolicy),
                                      (stove.supports, stove.StovePolicy),
                                      (faucet.supports, faucet.FaucetPolicy),
                                      (plating.supports, plating.PlatingPolicy),
                                      (cabinet.supports, cabinet.CabinetPolicy),
                                      (rack.supports, rack.RackPolicy),
                                      (button.supports, button.ButtonPolicy),
                                      (fridge.supports, fridge.FridgePolicy),
                                      (drawer.supports, drawer.DrawerPolicy)):
                if supports(command):
                    self.active = factory()
                    break
            else:
                self.active = CodePolicy()
        elif command != self.command:
            raise ValueError('instruction changed without resetting the policy')
        return self.active.act(observation)
