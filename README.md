# yalexs-ble-credentials

yalexs-ble-credentials stores, reads and clears the keypad PINs that a Yale or August lock holds. It sends its frames through a running [yalexs-ble](https://github.com/Yale-Libs/yalexs-ble) `PushLock`, in a lease of the lock.

## Requirements

yalexs-ble-credentials needs a yalexs-ble whose `PushLock` has `lease_lock()`. `import yalexs_ble_credentials` raises `ImportError` with a yalexs-ble that lacks `lease_lock()`.

## Usage

The five calls are async functions: `get_keycode`, `set_keycode`, `clear_keycode`, `clear_all_keycodes` and `set_keycode_schedule`. Each takes the `PushLock` first.

`clear_all_keycodes` clears the lock's PINs: those the vendor's apps and cloud loaded, as well as the consumer's own. Whether it clears every credential slot or only the PINs is not established.

This call stores the PIN 135790 in keypad slot 100, where `push_lock` is a `PushLock` the consumer has started:

```python
from yalexs_ble_credentials import set_keycode

await set_keycode(push_lock, 100, "135790")
```

[Keycodes](docs/keycodes.md) describes what each call sends, the values a consumer supplies, the schedules, and what each call raises.
