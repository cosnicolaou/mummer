nucmer --delta batch.delta --maxmatch --batch 5000 $D/small_reads_1.fa $D/small_reads_0.fa
nucmer --delta no_batch.delta --maxmatch $D/small_reads_1.fa $D/small_reads_0.fa
diff <(ufasta sort -H no_batch.delta) <(ufasta sort -H batch.delta)

# Verify multi-threaded sharding partitions queries deterministically without drops or duplicates
for s in 0 1 2 3; do
  nucmer --delta shard_${s}.delta --maxmatch --batch 5000 -t 4 --shard-id ${s} --num-shards 4 $D/small_reads_1.fa $D/small_reads_0.fa
done
{ head -n 2 shard_0.delta; for s in 0 1 2 3; do tail -n +3 shard_${s}.delta; done; } > sharded_combined.delta
diff <(ufasta sort -H no_batch.delta) <(ufasta sort -H sharded_combined.delta)

# Test batch-level checkpoint and resume with simulated mid-batch crash tail
nucmer --delta resume.delta --maxmatch --batch 5000 --resume --stop-after-batch 2 $D/small_reads_1.fa $D/small_reads_0.fa
test -f resume.delta.ckpt
printf '>corrupt_ref corrupt_qry 100 100\n1 50 1 50 0 0 0\n' >> resume.delta

# Verify mismatched options are rejected when a checkpoint exists
if nucmer --delta resume.delta --maxmatch --batch 6000 --resume $D/small_reads_1.fa $D/small_reads_0.fa 2>/dev/null; then
  echo "ERROR: Expected resume with mismatched --batch to fail" >&2
  exit 1
fi

# Resume with matching options, finish remaining batches, and verify checkpoint cleanup + exact output
nucmer --delta resume.delta --maxmatch --batch 5000 --resume $D/small_reads_1.fa $D/small_reads_0.fa
test ! -f resume.delta.ckpt
diff <(ufasta sort -H no_batch.delta) <(ufasta sort -H resume.delta)

# Test multi-threaded sharded --resume + --progress
nucmer --delta shard_ref.delta --maxmatch --batch 5000 --shard-id 1 --num-shards 3 -t 4 $D/small_reads_1.fa $D/small_reads_0.fa
nucmer --delta shard_resume.delta --maxmatch --batch 5000 --shard-id 1 --num-shards 3 -t 4 --progress --resume --stop-after-batch 2 $D/small_reads_1.fa $D/small_reads_0.fa
test -f shard_resume.delta.ckpt
printf '>corrupt_ref corrupt_qry 100 100\n1 50 1 50 0 0 0\n' >> shard_resume.delta

# Verify mismatched --shard-id is rejected
if nucmer --delta shard_resume.delta --maxmatch --batch 5000 --shard-id 2 --num-shards 3 -t 4 --resume $D/small_reads_1.fa $D/small_reads_0.fa 2>/dev/null; then
  echo "ERROR: Expected resume with mismatched --shard-id to fail" >&2
  exit 1
fi

nucmer --delta shard_resume.delta --maxmatch --batch 5000 --shard-id 1 --num-shards 3 -t 4 --progress --resume $D/small_reads_1.fa $D/small_reads_0.fa
test ! -f shard_resume.delta.ckpt
diff <(ufasta sort -H shard_ref.delta) <(ufasta sort -H shard_resume.delta)

# Verify rand() state for 'N' base replacement is preserved bit-for-bit across --resume
awk '/^>/{print; next} {print substr($0,1,20) "NNNNNNNNNN" substr($0,31)}' $D/small_reads_1.fa > small_reads_1_with_n.fa
nucmer --delta batch_n.delta --maxmatch --batch 5000 small_reads_1_with_n.fa $D/small_reads_0.fa
nucmer --delta resume_n.delta --maxmatch --batch 5000 --resume --stop-after-batch 2 small_reads_1_with_n.fa $D/small_reads_0.fa
grep -q '^rand_calls=[1-9]' resume_n.delta.ckpt
nucmer --delta resume_n.delta --maxmatch --batch 5000 --resume small_reads_1_with_n.fa $D/small_reads_0.fa
test ! -f resume_n.delta.ckpt
diff <(ufasta sort -H batch_n.delta) <(ufasta sort -H resume_n.delta)
