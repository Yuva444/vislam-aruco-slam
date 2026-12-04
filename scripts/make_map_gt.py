"""Turn tape-measured marker positions into the surveyed map file (map_gt.json) used for anchors / metrics.

  python scripts/make_map_gt.py data/room_map/markers.csv --marker-size 0.15 --out data/room_map/map_gt.json

markers.csv (one row per marker, metres, room frame: x and y along the floor, z up):
  id,x,y,z,facing
  0,0.00,2.10,1.40,-y
  1,1.80,4.00,1.30,-y
x,y,z = centre of the marker; facing = direction the printed side points, i.e. INTO the room: +x, -x, +y or -y
(a marker on the wall at y=4 m, looking back into the room towards smaller y, has facing -y).

Marker frame (OpenCV/ArUco): x = right as seen by someone looking at the marker, y = up (+z), z = out of the marker."""
import argparse, csv, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vislam.dataset import save_map

FACING = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}


def marker_pose(x, y, z, facing):
    n = np.array([*FACING[facing], 0.0])                 # marker z-axis = outward normal (into the room)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(-n, up)                             # viewer looks along -n
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, np.cross(n, right), n, [x, y, z]
    return T


def read_markers(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            row = {k.strip().lower(): v.strip() for k, v in row.items() if k}
            f = row["facing"].replace(" ", "").lower()
            if f not in FACING:
                raise SystemExit(f"marker {row['id']}: facing must be one of +x -x +y -y, got '{row['facing']}'")
            out[int(row["id"])] = marker_pose(float(row["x"]), float(row["y"]), float(row["z"]), f)
    if not out:
        raise SystemExit("no markers found in " + path)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--marker-size", type=float, required=True, help="measured black square [m]")
    ap.add_argument("--out", default="data/room_map/map_gt.json")
    a = ap.parse_args()
    m = read_markers(a.csv)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_map(a.out, m, a.marker_size)
    print(f"wrote {a.out}: {len(m)} markers (ids {sorted(m)}), size {a.marker_size} m")
