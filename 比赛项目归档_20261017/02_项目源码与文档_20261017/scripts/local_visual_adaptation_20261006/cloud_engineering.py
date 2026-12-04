"""Portable cloud preparation and engineering only. No formal training dispatch."""
import argparse
from pathlib import Path
from . import engineering
from .data import prepare

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','smoke']);p.add_argument('--project',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    engineering.ROOT=Path(a.project).resolve();engineering.WEIGHTS=Path(a.weights).resolve();engineering.OUT=Path(a.out).resolve()
    if a.stage=='prepare':prepare(engineering.ROOT,engineering.WEIGHTS,engineering.OUT)
    else:engineering.smoke()
if __name__=='__main__':main()
