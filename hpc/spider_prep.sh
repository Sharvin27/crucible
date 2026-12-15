#!/bin/bash
# Download Spider or BIRD dev and rebuild the audited task files that the spider, spider_fixed and bird environments
# read (docs/PUBLIC_SQL.md). The audit is reproducible, so the files match the ones described there. Spider is needed
# for training; BIRD only for the final test, so it can be prepared while training runs.
#
#   CRUCIBLE_SQL_DIR=$PWD/data WORKERS=20 bash hpc/spider_prep.sh spider
#   CRUCIBLE_SQL_DIR=$PWD/data WORKERS=6 bash hpc/spider_prep.sh bird
set -eu
cd "$(dirname "$0")/.." || exit 1
R=${CRUCIBLE_SQL_DIR:?}; PY=${PY:-python}; W=${WORKERS:-8}
mkdir -p $R/raw/spider $R/raw/bird_dev $R/audit

get() { # get <url> <file> <sha256>: download unless the file is already there and matches
  [ -e "$2" ] && echo "$3  $2" | sha256sum -c --quiet 2>/dev/null && return
  curl -sSL --retry 3 -o "$2" "$1"
  echo "$3  $2" | sha256sum -c --quiet
}

case ${1:?spider or bird} in
spider)
  get "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t" \
    $R/raw/spider/spider_data.zip 00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b
  B=$R/raw/spider/spider_data
  [ -d $B ] || unzip -q $R/raw/spider/spider_data.zip -d $R/raw/spider
  $PY -m crucible.cli audit-sql --questions $B/train_spider.json $B/train_others.json --databases $B/database \
    --out $R/spider_train.jsonl --json $R/audit/spider_train.json --tries 100 --workers $W
  $PY -m crucible.cli audit-sql --questions $B/test.json --databases $B/test_database \
    --out $R/spider_test.jsonl --json $R/audit/spider_test.json --tries 100 --workers $W ;;
bird)
  get https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip $R/raw/bird_dev/dev.zip \
    cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630
  B=$R/raw/bird_dev/dev_20240627
  [ -d $B ] || unzip -q $R/raw/bird_dev/dev.zip -d $R/raw/bird_dev
  [ -d $B/dev_databases ] || unzip -q $B/dev_databases.zip -d $B
  $PY -m crucible.cli audit-sql --questions $B/dev.json --databases $B/dev_databases --out $R/bird_dev.jsonl \
    --json $R/audit/bird_dev.json --tries 100 --workers $W ;;
esac
sha256sum $R/*.jsonl
