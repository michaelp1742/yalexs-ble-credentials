# yalexs-ble-credentials

This library is for reading, setting and clearing the keypad PINs that a Yale or August lock holds, through a [yalexs-ble](https://github.com/Yale-Libs/yalexs-ble) `PushLock`.

## Requirements

This library needs a yalexs-ble whose `PushLock` has `lease_lock()`, which that yalexs-ble reports with the `lease` key in `PushLock.supported_options()`. Each of this library's calls raises `NotImplementedError`, before it sends anything, when the `supported_options()` of the `PushLock` it is given lacks the `lease` key.

## Usage

The calls are `get_keycode`, `set_keycode`, `clear_keycode`, `clear_all_keycodes` and `set_keycode_schedule`, and each takes the `PushLock` first. `clear_all_keycodes` clears the lock's PINs, those the vendor's apps and cloud loaded as well as the caller's own. Whether it clears every credential slot or only the PINs is not established.

This call programs the PIN 135790 into keypad slot 5, where `push_lock` is a `PushLock` the caller has started:

```python
from yalexs_ble_credentials import set_keycode

await set_keycode(push_lock, 5, "135790")
```
