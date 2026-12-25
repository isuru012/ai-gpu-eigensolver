"""Tool-free policy configuration grammar for a future registered campaign."""
from itertools import product
import json


FIELDS = {
    "fp64": {},
    "fixed": {"step": (8,17,25)},
    "size": {},
    "cost": {"cadence": (5,10), "horizon": (3,8), "floor_multiplier": (1,4),
             "margin_percent": (0,10,25)},
}


def unique_keys(pairs):
    obj = {}
    for name,value in pairs:
        if name in obj:
            raise ValueError("Duplicate field")
        obj[name]=value
    return obj


def parse(text):
    if not isinstance(text,str) or len(text)>1024:
        raise ValueError("Expected a short JSON object")
    config=json.loads(text,object_pairs_hook=unique_keys)
    if not isinstance(config,dict) or type(config.get("family")) is not str:
        raise ValueError("Expected a policy family")
    fields=FIELDS.get(config["family"])
    if fields is None or set(config)!={"family",*fields}:
        raise ValueError("Unexpected policy family or fields")
    for field,choices in fields.items():
        if type(config[field]) is not int or config[field] not in choices:
            raise ValueError(f"Not an allowed value for {field}")
    return config


def deterministic_candidates():
    """Round-robin by family with lexicographic costs after broad coverage."""
    families=("fp64","fixed","size","cost")
    cursors = {}
    for family in families:
        fields=FIELDS[family]
        cursors[family]=iter([dict(family=family,**dict(zip(fields,row)))
                              for row in product(*fields.values())])
    while cursors:
        for family in families:
            if family not in cursors:
                continue
            candidate=next(cursors[family],None)
            if candidate is None:
                del cursors[family]
            else:
                yield candidate
