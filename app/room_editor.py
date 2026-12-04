"""Interactive room editor (Streamlit custom component): reshape the room, drag/insert/delete path nodes and place
ArUco markers on the walls.

The front end is a single static file, app/room_editor/index.html, so no Node/npm build is needed."""
import os
import streamlit.components.v1 as components

_component = components.declare_component("room_editor", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "room_editor"))


def room_editor(wp, markers, room, rev, speed=0.8, key="room_editor"):
    """Show the editor.  Returns {"rev", "wp": [[x, y], ...], "room": [[x, y], ...], "markers": [[id, x, y, nx, ny, z], ...]}
    after the user changes something, else None.  Bump `rev` to push a new room/path/markers into the editor."""
    return _component(wp=[[float(x), float(y)] for x, y in wp], markers=[[float(v) for v in m] for m in markers],
                      room=[[float(x), float(y)] for x, y in room], rev=int(rev), speed=float(speed), key=key, default=None)
