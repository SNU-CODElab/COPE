"""Minimal usage example. Run: python examples/run_selector.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cope.selector import KVCacheSelector

sel = KVCacheSelector.load()
ctx = dict(hardware="A5000", model="Llama-3.1-8B-Instruct",
           cp=4, collective="allgather", seq=32768)

print("== fastest ==")
print(sel.select(**ctx, objective="fastest"))

print("\n== most accurate (least-loss compression) ==")
print(sel.select(**ctx, objective="accurate"))

print("\n== fast-accurate, weighted (w=0.5) ==")
print(sel.select(**ctx, objective="fast-accurate", weight=0.5))

print("\n== fast-accurate, ε-constraint (quality-loss budget 0.05) ==")
print(sel.select(**ctx, objective="fast-accurate", scalarization="eps", budget=0.05))

print("\n== full candidate table ==")
print(sel.predict_candidates(**ctx).round(3).to_string(index=False))
