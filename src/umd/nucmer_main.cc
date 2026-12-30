#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>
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

struct batch_checkpoint {
  uint64_t    completed_batches = 0;
  int64_t     ref_offset        = 0;
  int64_t     output_offset     = 0;
  uint64_t    rand_calls        = 0;
  double      completed_secs    = 0.0;
  std::string config;
};

static std::string file_fingerprint(const char* path) {
  getrealpath rp(path);
  struct stat st;
  if(::stat(path, &st) != 0)
    return std::string(static_cast<const char*>(rp)) + ":err";
  std::ostringstream oss;
  oss << static_cast<const char*>(rp) << ':' << static_cast<int64_t>(st.st_size)
      << ':' << static_cast<int64_t>(st.st_mtime);
  return oss.str();
}

static std::string build_checkpoint_config(const nucmer_cmdline& args,
                                           const mummer::nucmer::Options& opts,
                                           size_t batch_size) {
  std::ostringstream oss;
  oss << "ref=" << file_fingerprint(args.ref_arg) << "|qry=";
  for(size_t i = 0; i < args.qry_arg.size(); ++i) {
    if(i > 0) oss << ',';
    oss << file_fingerprint(args.qry_arg[i]);
  }
  const char* fmt = args.sam_short_given ? "sam_short"
                  : (args.sam_long_given ? "sam_long" : "delta");
  oss << "|batch=" << batch_size
      << "|fmt=" << fmt
      << "|match=" << static_cast<int>(opts.match)
      << "|ori=" << static_cast<int>(opts.orientation)
      << "|minlen=" << opts.min_len
      << "|minalign=" << args.minalign_arg
      << "|breaklen=" << opts.break_len
      << "|mincluster=" << opts.min_output_score
      << "|diagdiff=" << opts.fixed_separation
      << "|diagfactor=" << std::setprecision(17) << opts.separation_factor
      << "|maxgap=" << opts.max_separation
      << "|noextend=" << (!opts.do_extend ? 1 : 0)
      << "|noopt=" << (opts.to_seqend ? 1 : 0)
      << "|nosimp=" << (opts.do_shadows ? 1 : 0)
      << "|genome=" << (args.genome_flag ? 1 : 0);
  return oss.str();
}

static bool read_checkpoint(const std::string& path, batch_checkpoint& out) {
  struct stat st;
  if(::stat(path.c_str(), &st) != 0) {
    if(errno == ENOENT)
      return false;
    nucmer_cmdline::error() << "Failed to stat checkpoint file '" << path << "': " << std::strerror(errno);
  }
  std::ifstream is(path);
  if(!is.good())
    nucmer_cmdline::error() << "Failed to open checkpoint file '" << path << "'";

  int  version = 0;
  bool has_batches = false, has_ref_off = false, has_out_off = false, has_config = false;
  std::string line;
  while(std::getline(is, line)) {
    const size_t eq = line.find('=');
    if(eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq);
    const std::string val = line.substr(eq + 1);
    try {
      if(key == "version") {
        version = std::stoi(val);
      } else if(key == "completed_batches") {
        out.completed_batches = std::stoull(val);
        has_batches = true;
      } else if(key == "ref_offset") {
        out.ref_offset = std::stoll(val);
        has_ref_off = true;
      } else if(key == "output_offset") {
        out.output_offset = std::stoll(val);
        has_out_off = true;
      } else if(key == "rand_calls") {
        out.rand_calls = std::stoull(val);
      } else if(key == "completed_secs") {
        out.completed_secs = std::stod(val);
      } else if(key == "config") {
        out.config = val;
        has_config = true;
      }
    } catch(const std::exception&) {
      nucmer_cmdline::error() << "Malformed value for '" << key << "' in checkpoint file '" << path << "'";
    }
  }
  if(version != 1 || !has_batches || !has_ref_off || !has_out_off || !has_config ||
     out.ref_offset < 0 || out.output_offset < 0)
    nucmer_cmdline::error() << "Invalid or corrupt checkpoint file '" << path << "'; remove it to start a fresh run";
  return true;
}

static void write_checkpoint(const std::string& path, const batch_checkpoint& ckpt) {
  const std::string tmp_path = path + ".tmp";
  {
    std::ofstream os(tmp_path, std::ios::binary | std::ios::out | std::ios::trunc);
    if(!os.good())
      nucmer_cmdline::error() << "Failed to open temporary checkpoint file '" << tmp_path << "'";
    os << "version=1\n"
       << "completed_batches=" << ckpt.completed_batches << '\n'
       << "ref_offset=" << ckpt.ref_offset << '\n'
       << "output_offset=" << ckpt.output_offset << '\n'
       << "rand_calls=" << ckpt.rand_calls << '\n'
       << "completed_secs=" << std::setprecision(17) << ckpt.completed_secs << '\n'
       << "config=" << ckpt.config << '\n';
    os.flush();
    if(!os.good())
      nucmer_cmdline::error() << "Failed to write temporary checkpoint file '" << tmp_path << "'";
  }
  if(std::rename(tmp_path.c_str(), path.c_str()) != 0)
    nucmer_cmdline::error() << "Failed to rename checkpoint file '" << tmp_path << "' to '" << path
                            << "': " << std::strerror(errno);
}

typedef std::vector<const char*>::const_iterator         path_iterator;
typedef jellyfish::stream_manager<path_iterator>         stream_manager;
typedef jellyfish::whole_sequence_parser<stream_manager> sequence_parser;

void query_thread(mummer::nucmer::FileAligner* aligner, sequence_parser* parser,
                  thread_pipe::ostream_buffered* printer, const nucmer_cmdline* args) {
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
  aligner->thread_align_file(*parser, print_function);
  output_it.done();
}

void query_long(mummer::nucmer::FileAligner* aligner, sequence_parser* parser,
                thread_pipe::ostream_buffered* printer, const nucmer_cmdline* args) {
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
      mummer::nucmer::FastaRecordSeq Query(j->data[i].seq.c_str(), j->data[i].seq.length(), j->data[i].header.c_str());
      aligner->align_long_sequences(Query, print_function);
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

  if(!args.qry_arg.empty() && args.qry_arg.size() != 1 && !(args.sam_short_given || args.sam_long_given))
    nucmer_cmdline::error() << "Multiple query file is only supported with the SAM output format";

  std::unique_ptr<mummer::nucmer::FileAligner> aligner;
  std::ifstream reference;

  if(args.load_given) {
    mummer::nucmer::sequence_info reference_info(args.ref_arg);
    mummer::mummer::sparseSA SA(reference_info.sequence, args.load_arg);
    aligner.reset(new mummer::nucmer::FileAligner(std::move(reference_info), std::move(SA), opts));
  } else {
    reference.open(args.ref_arg, std::ios::binary);
    if(!reference.good())
      nucmer_cmdline::error() << "Failed to open reference file '" << args.ref_arg << "'";
  }

  const size_t batch_size = args.batch_given ? args.batch_arg : std::numeric_limits<size_t>::max();
  const bool use_checkpoint = args.resume_flag && !args.load_given && !args.qry_arg.empty();
  const std::string ckpt_file = output_file + ".ckpt";
  const std::string ckpt_config = use_checkpoint ? build_checkpoint_config(args, opts, batch_size) : std::string();

  std::ofstream os;
  uint64_t batch_idx = 0;
  uint64_t total_rand_calls = 0;
  bool resumed = false;

  if(use_checkpoint) {
    batch_checkpoint ckpt;
    if(read_checkpoint(ckpt_file, ckpt)) {
      if(ckpt.config != ckpt_config)
        nucmer_cmdline::error() << "Checkpoint '" << ckpt_file
                                << "' does not match current inputs or options; remove it to start a fresh run";
      struct stat ref_st;
      if(::stat(args.ref_arg, &ref_st) != 0 || static_cast<int64_t>(ref_st.st_size) < ckpt.ref_offset)
        nucmer_cmdline::error() << "Reference file '" << args.ref_arg
                                << "' is smaller than checkpoint offset (" << ckpt.ref_offset << ")";
      struct stat out_st;
      if(::stat(output_file.c_str(), &out_st) != 0 || static_cast<int64_t>(out_st.st_size) < ckpt.output_offset)
        nucmer_cmdline::error() << "Output file '" << output_file
                                << "' is missing or smaller than checkpoint offset (" << ckpt.output_offset << ")";
      if(::truncate(output_file.c_str(), static_cast<off_t>(ckpt.output_offset)) != 0)
        nucmer_cmdline::error() << "Failed to truncate output file '" << output_file << "' to "
                                << ckpt.output_offset << " bytes: " << std::strerror(errno);
      os.open(output_file, std::ios::binary | std::ios::in | std::ios::out | std::ios::ate);
      if(!os.good() || static_cast<int64_t>(os.tellp()) != ckpt.output_offset)
        nucmer_cmdline::error() << "Failed to reopen output file '" << output_file << "' for resume";
      reference.seekg(static_cast<std::streamoff>(ckpt.ref_offset), std::ios::beg);
      if(!reference.good())
        nucmer_cmdline::error() << "Failed to seek reference file '" << args.ref_arg << "' to offset " << ckpt.ref_offset;
      batch_idx = ckpt.completed_batches;
      total_rand_calls = ckpt.rand_calls;
      for(uint64_t i = 0; i < total_rand_calls; ++i)
        (void)std::rand();
      resumed = true;
      std::cerr << "[nucmer] Resuming from checkpoint '" << ckpt_file << "' after batch "
                << batch_idx << " (output truncated to " << ckpt.output_offset << " bytes)" << std::endl;
    }
  }

  if(!args.qry_arg.empty() && !resumed) {
    os.open(output_file, std::ios::binary | std::ios::out | std::ios::trunc);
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

  bool first_iter = true;
  bool stopped_early = false;
  while(args.load_given ? first_iter : (reference.peek() != EOF)) {
    first_iter = false;
    ++batch_idx;

    if(!args.load_given) {
      aligner.reset(new mummer::nucmer::FileAligner(reference, batch_size,  opts));
      total_rand_calls += aligner->reference_info().n_replaced;
    }

    bool    ref_at_eof = true;
    int64_t ref_offset = 0;
    if(!args.load_given) {
      ref_at_eof = (reference.peek() == EOF);
      if(ref_at_eof) {
        reference.clear();
        reference.seekg(0, std::ios::end);
        ref_offset = static_cast<int64_t>(reference.tellg());
      } else {
        ref_offset = static_cast<int64_t>(reference.tellg());
      }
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

    thread_pipe::ostream_buffered output(os);
    stream_manager     streams(args.qry_arg.cbegin(), args.qry_arg.cend());
    const unsigned int nb_threads = args.threads_given ? args.threads_arg : 2;
#ifdef _OPENMP
    if(args.threads_given) omp_set_num_threads(nb_threads);
#endif // _OPENMP

    if(!args.genome_flag) {
      sequence_parser    parser(4 * nb_threads, 10, args.max_chunk_arg, 1, streams);

#ifdef _OPENMP
#pragma omp parallel
      {
        query_thread(aligner.get(), &parser, &output, &args);
      }
#else // _OPENMP
      std::vector<std::thread> threads;
      for(unsigned int i = 0; i < nb_threads; ++i)
        threads.push_back(std::thread(query_thread, aligner.get(), &parser, &output, &args));

      for(auto& th : threads)
        th.join();
#endif // _OPENMP
    } else {
      // Genome flag on
      sequence_parser    parser(4, 1, 1, streams);
      query_long(aligner.get(), &parser, &output, &args);
    }

    output.close();
    if(!args.qry_arg.empty()) {
      os.flush();
      if(!os.good())
        nucmer_cmdline::error() << "Error while writing output file '" << output_file << "'";
    }

    const bool stop_now = (args.stop_after_batch_arg > 0 && batch_idx >= args.stop_after_batch_arg);
    if(use_checkpoint && (!ref_at_eof || stop_now)) {
      batch_checkpoint next_ckpt;
      next_ckpt.completed_batches = batch_idx;
      next_ckpt.ref_offset        = ref_offset;
      next_ckpt.output_offset     = static_cast<int64_t>(os.tellp());
      next_ckpt.rand_calls        = total_rand_calls;
      next_ckpt.config            = ckpt_config;
      write_checkpoint(ckpt_file, next_ckpt);
    }
    if(stop_now) {
      stopped_early = true;
      break;
    }
    if(ref_at_eof)
      break;
  }

  if(!args.qry_arg.empty()) {
    os.flush();
    if(!os.good())
      nucmer_cmdline::error() << "Error while closing output file '" << output_file << "'";
    os.close();
  }
  if(use_checkpoint && !stopped_early)
    std::remove(ckpt_file.c_str());

  return 0;
}
