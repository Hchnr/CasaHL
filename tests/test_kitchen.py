import numpy as np
import pytest

from casahl.kitchen import KitchenPolicy


def obs(command):
    return {'command': command, 'rgb': np.zeros((3, 256, 256, 3), 'uint8'),
            'state16': np.array([0, 0, 0, 0, 0, 0, 1, .2, 0, .35, 1, 0, 0, 0, .025, -.025])}


@pytest.mark.parametrize('command,controller', [
    ('Open the right drawer.', 'DrawerPolicy'),
    ('Shut the door of the toaster oven.', 'ClosingPolicy'),
    ('Close the fridge.', 'FridgePolicy'),
    ('Turn on the microwave.', 'ButtonPolicy'),
    ('Open both cabinet doors.', 'CabinetPolicy'),
    ('Slide the top rack of the dishwasher out.', 'RackPolicy'),
    ('Turn on the sink faucet.', 'FaucetPolicy'),
    ('Turn the electric kettle on.', 'KettlePolicy'),
    ('Open the stand mixer head.', 'MixerPolicy'),
    ('Turn off the rear right burner of the stove.', 'StovePolicy'),
    ('Place the toasted item on a plate.', 'PlatingPolicy'),
    ('Put the apple into the cupboard.', 'CodePolicy'),
])
def test_route_by_instruction_and_reset(command, controller):
    kitchen = KitchenPolicy()
    action = kitchen.act(obs(command))
    assert action.shape == (1, 12)
    assert kitchen.diagnostics()['controller'] == controller
    assert np.allclose(action[0, :6], 0)
    with pytest.raises(ValueError, match='changed'):
        kitchen.act(obs('a new task'))
    kitchen.reset()
    assert not kitchen.diagnostics()
    assert kitchen.error is None
    kitchen.act(obs('Close the fridge.'))
    assert kitchen.diagnostics()['controller'] == 'FridgePolicy'
