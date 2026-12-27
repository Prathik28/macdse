# SPDX-License-Identifier: Apache-2.0
"""Small file helpers that always close their files."""
import csv, json


def read_text(path, **kw):
    with open(path, **kw) as f:
        return f.read()


def write_text(path, text):
    with open(path, "w") as f:
        f.write(text)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
