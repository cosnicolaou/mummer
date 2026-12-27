nucmer --delta batch.delta --maxmatch --batch 5000 $D/small_reads_1.fa $D/small_reads_0.fa
nucmer --delta no_batch.delta --maxmatch $D/small_reads_1.fa $D/small_reads_0.fa
diff <(ufasta sort -H no_batch.delta) <(ufasta sort -H batch.delta)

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
