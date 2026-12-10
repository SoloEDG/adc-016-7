"""Deterministic event feeds with skewed feature history and feedback delays."""
import random


def example():
    return [
        {"type":"feature","id":"p0","entity":"上海","effective":4,"seen":4,"value":3.0},
        {"type":"feature","id":"p1","entity":"苏州","effective":5,"seen":5,"value":4.0},
        {"type":"feature","id":"p2","entity":"上海","effective":30,"seen":30,"value":6.0},
        {"type":"impression","id":"a","entity":"上海","time":10,"seen":10,"group":"g0","cohort":"east","score":0.75},
        {"type":"impression","id":"b","entity":"苏州","time":10,"seen":10,"group":"g0","cohort":"west","score":0.25},
        {"type":"impression","id":"c","entity":"上海","time":11,"seen":11,"group":"g1","cohort":"east","score":0.9},
        {"type":"label","id":"la","sample":"a","time":14,"seen":15,"label":1},
        {"type":"label","id":"lb","sample":"b","time":16,"seen":20,"label":0},
        {"type":"label","id":"lc","sample":"c","time":17,"seen":35,"label":1},
    ]


def generate(size, seed=16):
    rng = random.Random(seed)
    for i in range(size):
        time = i + 100
        entity = "Hot" if rng.random() < 0.45 else f"Entity-{rng.randrange(64)}"
        sample = f"sample-{i:08d}"
        cohort = "east" if i % 5 else "west"
        value = rng.randrange(-16,17) / 8
        yield {"type":"feature","id":f"f{i}","entity":entity,"effective":time-1,
               "seen":time-1+rng.randrange(4),"value":value}
        yield {"type":"impression","id":sample,"entity":entity,"time":time,"seen":time,
               "group":f"g{i // 8}","cohort":cohort,"score":rng.randrange(1,20)/20}
        delay = rng.randrange(1, 8 if cohort == "east" else 91)
        yield {"type":"label","id":f"l{i}","sample":sample,"time":time+1,"seen":time+delay,
               "label":int(value > 0)}
