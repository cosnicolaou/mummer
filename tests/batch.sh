nucmer --delta batch.delta --maxmatch --batch 5000 $D/small_reads_1.fa $D/small_reads_0.fa
nucmer --delta no_batch.delta --maxmatch $D/small_reads_1.fa $D/small_reads_0.fa
diff <(ufasta sort -H no_batch.delta) <(ufasta sort -H batch.delta)

# Verify multi-threaded sharding partitions queries deterministically without drops or duplicates
for s in 0 1 2 3; do
  nucmer --delta shard_${s}.delta --maxmatch --batch 5000 -t 4 --shard-id ${s} --num-shards 4 $D/small_reads_1.fa $D/small_reads_0.fa
done
{ head -n 2 shard_0.delta; for s in 0 1 2 3; do tail -n +3 shard_${s}.delta; done; } > sharded_combined.delta
diff <(ufasta sort -H no_batch.delta) <(ufasta sort -H sharded_combined.delta)
