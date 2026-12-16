#!/usr/bin/env python3
"""Tiny BLE helper run with the clip-sdk venv: `clip_control.py MAC state|stop|start|usb-on|usb-off`.

Prints one JSON line. `state` reports {"state", "charging", "battery", "duration"} (duration: seconds recorded so far); `stop`/`start` only change
the recording state (they never delete anything on the Clip). `usb-on`/`usb-off` send AT+USB=on/off (SD card reader
over the cradle's USB port) and additionally report {"usb": true|false} from AT+USB?.
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "clip-sdk" / "src"))

from clip import ClipCommands, ClipDevice


async def main(mac: str, action: str) -> dict:
    async with ClipDevice(address=mac) as device:
        cmds = ClipCommands(device)
        if action == "stop":
            await cmds.stop_recording()
        elif action == "start":
            await cmds.start_recording()
        elif action == "usb-on":
            await cmds.usb_on()
        elif action == "usb-off":
            await cmds.usb_off()
        s = await cmds.get_state()
        out = {"state": s.state, "charging": s.charging, "battery": s.battery, "duration": s.duration}
        if action.startswith("usb-"):
            out["usb"] = await cmds.get_usb_status()
        return out


if __name__ == "__main__":
    print(json.dumps(asyncio.run(asyncio.wait_for(main(sys.argv[1], sys.argv[2]), 40))))
