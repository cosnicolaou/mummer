#include <iostream>
#include <fstream>
#include <iomanip>
#include <climits>
#include <cstdlib>
#include <thread>
#include <memory>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <mutex>
#include <utility>
#include <mummer/nucmer.hpp>
#include <src/umd/nucmer_cmdline.hpp>
#include <thread_pipe.hpp>

#undef _OPENMP
#ifdef _OPENMP
#include <omp.h>
#endif

struct getrealpath {
  const char *path, *res;
  getrealpath(const char* p) : path(p), res(realpath(p, nullptr)) { }
  ~getrealpath() { free((void*)res); }
  operator const char*() const { return res ? res : path; }
};

typedef std::vector<const char*>::const_iterator         path_iterator;
typedef jellyfish::stream_manager<path_iterator>         stream_manager;
typedef jellyfish::whole_sequence_parser<stream_manager> sequence_parser;

struct query_stats {
  uint64_t seqs  = 0;
  uint64_t bases = 0;
};

static query_stats count_query_stats(const std::vector<const char*>& paths,
                                     uint64_t shard_id, uint64_t num_shards) {
  query_stats res;
  std::vector<char> buf(1 << 20);
  uint64_t seq_idx = 0;
  for(const char* p : paths) {
    std::ifstream is(p, std::ios::binary);
    if(!is.good()) continue;
    char first = 0;
    if(!is.get(first)) continue;
    is.seekg(0);
    if(first == '>') {
      bool at_line_start = true;
      bool in_header     = false;
      bool keep          = false;
      while(is) {
        is.read(buf.data(), buf.size());
        std::streamsize n = is.gcount();
        for(std::streamsize i = 0; i < n; ++i) {
          const unsigned char c = static_cast<unsigned char>(buf[i]);
          if(at_line_start && c == '>') {
            keep = (num_shards <= 1) || ((seq_idx % num_shards) == shard_id);
            ++seq_idx;
            if(keep) ++res.seqs;
            in_header = true;
          } else if(c == '\n') {
            in_header = false;
          } else if(!in_header && keep && c > ' ') {
            ++res.bases;
          }
          at_line_start = (c == '\n');
        }
      }
    } else if(first == '@') {
      uint64_t line_in_rec = 0;
      bool keep          = false;
      bool at_line_start = true;
      while(is) {
        is.read(buf.data(), buf.size());
        std::streamsize n = is.gcount();
        for(std::streamsize i = 0; i < n; ++i) {
          const unsigned char c = static_cast<unsigned char>(buf[i]);
          if(at_line_start && line_in_rec == 0) {
            keep = (num_shards <= 1) || ((seq_idx % num_shards) == shard_id);
            ++seq_idx;
            if(keep) ++res.seqs;
          }
          if(c == '\n') {
            line_in_rec = (line_in_rec + 1) & 3;
            at_line_start = true;
          } else {
            if(line_in_rec == 1 && keep && c > ' ')
              ++res.bases;
            at_line_start = false;
          }
        }
      }
    }
  }
  return res;
}

static size_t count_ref_batches(const char* path, size_t chunk_size) {
  if(chunk_size == std::numeric_limits<size_t>::max())
    return 1;
  std::ifstream is(path, std::ios::binary);
  if(!is.good()) return 1;
  std::vector<char> buf(1 << 20);
  size_t batches = 0;
  size_t cur_bp  = 0;
  bool at_line_start = true;
  bool in_header     = false;
  bool has_seq       = false;
  while(is) {
    is.read(buf.data(), buf.size());
    std::streamsize n = is.gcount();
    for(std::streamsize i = 0; i < n; ++i) {
      const unsigned char c = static_cast<unsigned char>(buf[i]);
      if(at_line_start && c == '>') {
        if(has_seq && cur_bp >= chunk_size) {
          ++batches;
          cur_bp = 0;
        }
        cur_bp += 1; // separator '`'
        has_seq   = true;
        in_header = true;
      } else if(c == '\n') {
        in_header = false;
      } else if(!in_header && c > ' ') {
        ++cur_bp;
      }
      at_line_start = (c == '\n');
    }
  }
  if(has_seq && cur_bp > 0)
    ++batches;
  return batches > 0 ? batches : 1;
}

static std::string current_timestamp() {
  const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm tm_buf;
  localtime_r(&now, &tm_buf);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm_buf);
  return std::string(buf);
}

static std::string format_duration(double secs) {
  uint64_t s = static_cast<uint64_t>(secs < 0 ? 0 : secs);
  uint64_t h = s / 3600;
  uint64_t m = (s % 3600) / 60;
  uint64_t rem = s % 60;
  std::ostringstream oss;
  if(h > 0) oss << h << "h";
  if(h > 0 || m > 0) oss << m << "m";
  oss << rem << "s";
  return oss.str();
}

void query_thread(mummer::nucmer::FileAligner* aligner, sequence_parser* parser,
                  thread_pipe::ostream_buffered* printer, const nucmer_cmdline* args,
                  std::atomic<uint64_t>* queries_done, std::atomic<uint64_t>* bases_done,
                  std::atomic<uint64_t>* query_seq_idx, uint64_t shard_id, uint64_t num_shards) {
  auto output_it = printer->begin();
  const bool sam = args->sam_short_given || args->sam_long_given;

  auto print_function = [&](std::vector<mummer::postnuc::Alignment>&& als,
                            const mummer::nucmer::FastaRecordPtr& Af, const mummer::nucmer::FastaRecordSeq& Bf) {
    assert(Af.Id()[strlen(Af.Id()) - 1] != ' ');
    assert(Bf.Id().back() != ' ');
    if(!sam)
      mummer::postnuc::printDeltaAlignments(als, Af.Id(), Af.len(), Bf.Id(), Bf.len(), *output_it, args->minalign_arg);
    else
      mummer::postnuc::printSAMAlignments(als, Af, Bf, *output_it, args->sam_long_given, args->minalign_arg);
    if(output_it->tellp() > 1024)
      ++output_it;
  };
  aligner->thread_align_file(*parser, print_function, queries_done, bases_done,
                             query_seq_idx, shard_id, num_shards);
  output_it.done();
}

void query_long(mummer::nucmer::FileAligner* aligner, sequence_parser* parser,
                thread_pipe::ostream_buffered* printer, const nucmer_cmdline* args,
                std::atomic<uint64_t>* queries_done, std::atomic<uint64_t>* bases_done,
                std::atomic<uint64_t>* query_seq_idx, uint64_t shard_id, uint64_t num_shards) {
  auto output_it = printer->begin();
  auto print_function = [&](std::vector<mummer::postnuc::Alignment>&& als,
                            const mummer::nucmer::FastaRecordPtr& Af, const mummer::nucmer::FastaRecordSeq& Bf) {
    mummer::postnuc::printDeltaAlignments(als, Af.Id(), Af.len(), Bf.Id(), Bf.len(), *output_it, args->minalign_arg);
    if(output_it->tellp() > 1024)
      ++output_it;
  };

  while(true) {
    sequence_parser::job j(*parser);
    if(j.is_empty()) break;
    for(size_t i = 0; i < j->nb_filled; ++i) {
      if(num_shards > 1 && query_seq_idx) {
        const uint64_t seq_idx = query_seq_idx->fetch_add(1, std::memory_order_relaxed);
        if((seq_idx % num_shards) != shard_id)
          continue;
      }
      mummer::nucmer::FastaRecordSeq Query(j->data[i].seq.c_str(), j->data[i].seq.length(), j->data[i].header.c_str());
      aligner->align_long_sequences(Query, print_function);
      if(queries_done) queries_done->fetch_add(1, std::memory_order_relaxed);
      if(bases_done) bases_done->fetch_add(Query.len(), std::memory_order_relaxed);
    }
  }
  output_it.done();
}

int main(int argc, char *argv[]) {
  std::ios::sync_with_stdio(false);
  std::string cmdline(argv[0]); // Save command line
  for(int i = 1; i < argc; ++i) {
    cmdline += " ";
    cmdline += argv[i];
  }

  nucmer_cmdline args(argc, argv);
  mummer::nucmer::Options opts;
  opts.breaklen(args.breaklen_arg)
    .mincluster(args.mincluster_arg)
    .diagdiff(args.diagdiff_arg)
    .diagfactor(args.diagfactor_arg)
    .maxgap(args.maxgap_arg)
    .minmatch(args.minmatch_arg);
  if(args.noextend_flag) opts.noextend();
  if(args.nooptimize_flag) opts.nooptimize();
  if(args.nosimplify_flag) opts.nosimplify();
  if(args.forward_flag) opts.forward();
  if(args.reverse_flag) opts.reverse();
  if(args.mum_flag) opts.mum();
  if(args.maxmatch_flag) opts.maxmatch();

  const std::string output_file =
    args.delta_given ? args.delta_arg
    : (args.sam_short_given ? args.sam_short_arg
       : (args.sam_long_given ? args.sam_long_arg
          : args.prefix_arg + ".delta"));
  std::ofstream os;
  if(!args.qry_arg.empty()) {
    if(args.qry_arg.size() != 1 && !(args.sam_short_given || args.sam_long_given))
      nucmer_cmdline::error() << "Multiple query file is only supported with the SAM output format";
    os.open(output_file);
    if(!os.good())
      nucmer_cmdline::error() << "Failed to open output file '" << output_file << '\'';

    getrealpath real_ref(args.ref_arg), real_qry(args.qry_arg[0]);
    if(args.sam_short_given || args.sam_long_given) {
      os << "@HD\tVN:1.4\tSO:unsorted\n";
    } else {
      os << real_ref << ' ' << real_qry << '\n'
         << "NUCMER\n";
    }
  }
  thread_pipe::ostream_buffered output(os);

  std::unique_ptr<mummer::nucmer::FileAligner> aligner;
  std::ifstream reference;

  if(args.load_given) {
    mummer::nucmer::sequence_info reference_info(args.ref_arg);
    mummer::mummer::sparseSA SA(reference_info.sequence, args.load_arg);
    aligner.reset(new mummer::nucmer::FileAligner(std::move(reference_info), std::move(SA), opts));
  } else {
    reference.open(args.ref_arg);
    if(!reference.good())
      nucmer_cmdline::error() << "Failed to open reference file '" << args.ref_arg << "'";
  }

  const uint64_t num_shards = args.num_shards_arg;
  const uint64_t shard_id   = args.shard_id_arg;
  if(num_shards == 0)
    nucmer_cmdline::error() << "--num-shards must be >= 1";
  if(shard_id >= num_shards)
    nucmer_cmdline::error() << "--shard-id (" << shard_id << ") must be < --num-shards (" << num_shards << ")";

  const size_t batch_size = args.batch_given ? args.batch_arg : std::numeric_limits<size_t>::max();
  const query_stats qstats = (args.progress_flag && !args.qry_arg.empty())
    ? count_query_stats(args.qry_arg, shard_id, num_shards) : query_stats{};
  const uint64_t total_queries     = qstats.seqs;
  const uint64_t total_query_bases = qstats.bases;
  const size_t   total_batches     = (args.progress_flag && !args.load_given)
    ? count_ref_batches(args.ref_arg, batch_size) : 1;
  const std::string shard_prefix   = (num_shards > 1)
    ? ("Shard " + std::to_string(shard_id) + "/" + std::to_string(num_shards) + " ")
    : std::string();
  size_t batch_idx = 0;
  double completed_batches_secs = 0.0;

  do {
    ++batch_idx;
    const auto batch_start = std::chrono::steady_clock::now();
    const auto idx_start   = batch_start;
    if(args.progress_flag)
      std::cerr << "[nucmer " << current_timestamp() << "] " << shard_prefix
                << "Batch " << batch_idx << "/" << total_batches
                << ": loading and indexing reference..." << std::endl;

    if(!args.load_given)
      aligner.reset(new mummer::nucmer::FileAligner(reference, batch_size,  opts));

    const uint64_t ref_seqs = aligner->reference_info().size();
    if(args.progress_flag) {
      const double idx_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - idx_start).count();
      std::cerr << "[nucmer " << current_timestamp() << "] " << shard_prefix
                << "Batch " << batch_idx << "/" << total_batches << ": indexed " << ref_seqs
                << " reference sequences (" << aligner->reference_info().sequence.size()
                << " bp) in " << format_duration(idx_secs);
      if(!args.qry_arg.empty())
        std::cerr << "; aligning " << total_queries << " queries ("
                  << std::fixed << std::setprecision(1) << (total_query_bases / 1e6)
                  << " Mbp, ~" << (ref_seqs * total_queries) << " sequence comparisons)";
      std::cerr << std::endl;
    }

    if(args.sam_long_given || args.sam_short_given) { // Finish SAM header: ref sequence + program
      if(!args.batch_given) { // Batch is not compatible with SAM header
        const auto& info = aligner->reference_info();
        for(size_t i = 0; i < info.size(); ++i)
          os << "@SQ\tSN:" << info.header(i) << "\tLN:" << info.seq_size(i) << '\n';
      }
      os << "@PG\tID:nucmer\tPN:nucmer\tVN:" << PACKAGE_VERSION << "\tCL:\"" << cmdline << "\"\n";
      if(!os.good())
        nucmer_cmdline::error() << "Error while writing the SAM header";
    }


    if(args.save_given && !aligner->sa().save(args.save_arg))
      nucmer_cmdline::error() << "Can't save the suffix array to '" << args.save_arg << "'";

    stream_manager     streams(args.qry_arg.cbegin(), args.qry_arg.cend());
    const unsigned int nb_threads = args.threads_given ? args.threads_arg : 2;
#ifdef _OPENMP
    if(args.threads_given) omp_set_num_threads(nb_threads);
#endif // _OPENMP

    std::atomic<uint64_t> queries_done(0);
    std::atomic<uint64_t> bases_done(0);
    std::atomic<uint64_t> query_seq_idx(0);
    std::mutex              prog_mtx;
    std::condition_variable prog_cv;
    bool                    align_done = false;
    std::thread             progress_thread;
    const auto              align_start = std::chrono::steady_clock::now();

    if(args.progress_flag) {
      progress_thread = std::thread([&]() {
        std::vector<std::pair<double, uint64_t>> hist;
        hist.emplace_back(0.0, 0);
        std::unique_lock<std::mutex> lk(prog_mtx);
        while(!prog_cv.wait_for(lk, std::chrono::seconds(60), [&]() { return align_done; })) {
          const uint64_t qd = queries_done.load(std::memory_order_relaxed);
          const uint64_t bd = bases_done.load(std::memory_order_relaxed);
          const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - align_start).count();
          hist.emplace_back(elapsed, bd);

          // Adaptive sliding window over recent base throughput: clamp(15% of samples, 3m, 30m)
          const size_t win_samples = std::clamp<size_t>(
            static_cast<size_t>(hist.size() * 0.15), 3, 30);
          const size_t base_idx = hist.size() > win_samples ? (hist.size() - 1 - win_samples) : 0;
          const double dt = elapsed - hist[base_idx].first;
          const uint64_t db = bd >= hist[base_idx].second ? (bd - hist[base_idx].second) : 0;
          double bp_rate = (dt > 0.0 && db > 0) ? (static_cast<double>(db) / dt) : 0.0;
          if(bp_rate <= 0.0 && elapsed > 0.0 && bd > 0)
            bp_rate = static_cast<double>(bd) / elapsed;

          std::cerr << "[nucmer " << current_timestamp() << "] " << shard_prefix
                    << "Batch " << batch_idx << "/" << total_batches << ": "
                    << qd << "/" << total_queries << " queries, "
                    << std::fixed << std::setprecision(1) << (bd / 1e6) << "/"
                    << (total_query_bases / 1e6) << " Mbp";
          if(total_query_bases > 0) {
            const double pct = 100.0 * static_cast<double>(bd) / static_cast<double>(total_query_bases);
            std::cerr << " (" << std::fixed << std::setprecision(1) << pct << "%)";
          }
          std::cerr << ", elapsed " << format_duration(elapsed);
          if(bp_rate > 0.0 && total_query_bases > bd) {
            const double batch_eta = static_cast<double>(total_query_bases - bd) / bp_rate;
            std::cerr << ", batch ETA ~" << format_duration(batch_eta);
            if(total_batches > 1) {
              const size_t rem_batches = total_batches - batch_idx;
              const double est_batch_dur = (batch_idx > 1)
                ? (completed_batches_secs / static_cast<double>(batch_idx - 1))
                : (std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_start).count() + batch_eta);
              const double total_eta = batch_eta + est_batch_dur * static_cast<double>(rem_batches);
              std::cerr << ", total ETA ~" << format_duration(total_eta);
            }
          }
          std::cerr << std::endl;
        }
      });
    }

    if(!args.genome_flag) {
      sequence_parser    parser(4 * nb_threads, 10, args.max_chunk_arg, 1, streams);

#ifdef _OPENMP
#pragma omp parallel
      {
        query_thread(aligner.get(), &parser, &output, &args, &queries_done, &bases_done,
                     &query_seq_idx, shard_id, num_shards);
      }
#else // _OPENMP
      std::vector<std::thread> threads;
      for(unsigned int i = 0; i < nb_threads; ++i)
        threads.push_back(std::thread(query_thread, aligner.get(), &parser, &output, &args,
                                      &queries_done, &bases_done, &query_seq_idx, shard_id, num_shards));

      for(auto& th : threads)
        th.join();
#endif // _OPENMP
    } else {
      // Genome flag on
      sequence_parser    parser(4, 1, 1, streams);
      query_long(aligner.get(), &parser, &output, &args, &queries_done, &bases_done,
                 &query_seq_idx, shard_id, num_shards);
    }

    if(args.progress_flag) {
      {
        std::lock_guard<std::mutex> lk(prog_mtx);
        align_done = true;
      }
      prog_cv.notify_all();
      progress_thread.join();
      const uint64_t qd = queries_done.load(std::memory_order_relaxed);
      const uint64_t bd = bases_done.load(std::memory_order_relaxed);
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - align_start).count();
      completed_batches_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_start).count();
      std::cerr << "[nucmer " << current_timestamp() << "] " << shard_prefix
                << "Batch " << batch_idx << "/" << total_batches << " complete: "
                << qd << " queries (" << std::fixed << std::setprecision(1) << (bd / 1e6) << " Mbp), "
                << (qd * ref_seqs) << " comparisons in " << format_duration(elapsed) << std::endl;
    }
  } while(!args.load_given && reference.peek() != EOF);
  output.close();
  os.close();

  return 0;
}
