// Ling-3.2-air vision oracle built on llama.cpp's mtmd C API (read-only use;
// this file links the existing llama.cpp build, no llama.cpp source is
// modified). Dumps the LING3VL vision-tower + projector output for one image:
// the final image embeddings, their count, and each token's M-RoPE decoder
// position (t, x, y).
//
// Usage: ling_vision_oracle --mmproj FILE --image FILE.ppm --out DIR
// Writes <out>/embeddings.f32  (n_tokens * n_embd float32, row-major)
//         <out>/positions.tsv   (n_tokens rows: token_index t x y)
//         <out>/meta.txt        (n_embd, n_tokens, n_pos)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd.h"

namespace {

struct PpmImage {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> rgb;
};

// Minimal P6 (binary) PPM reader sufficient for oracle fixtures.
bool ReadPpm(const std::string& path, PpmImage* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    return false;
  }
  std::string magic;
  f >> magic;
  if (magic != "P6") {
    return false;
  }
  int maxval = 0;
  // Skip a single-line comment if present.
  f >> std::ws;
  if (f.peek() == '#') {
    std::string line;
    std::getline(f, line);
  }
  f >> out->width >> out->height >> maxval;
  f.get();  // single whitespace before raster
  if (maxval != 255 || out->width <= 0 || out->height <= 0) {
    return false;
  }
  out->rgb.resize(static_cast<std::size_t>(out->width) * out->height * 3);
  f.read(reinterpret_cast<char*>(out->rgb.data()),
         static_cast<std::streamsize>(out->rgb.size()));
  return f.gcount() == static_cast<std::streamsize>(out->rgb.size());
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string mmproj_path;
  std::string image_path;
  std::string out_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--mmproj" && i + 1 < argc) {
      mmproj_path = argv[++i];
    } else if (arg == "--image" && i + 1 < argc) {
      image_path = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }
  if (model_path.empty() || mmproj_path.empty() || image_path.empty() ||
      out_dir.empty()) {
    std::fprintf(stderr,
                 "usage: ling_vision_oracle --model FILE --mmproj FILE "
                 "--image FILE --out DIR\n");
    return 2;
  }

  PpmImage img;
  if (!ReadPpm(image_path, &img)) {
    std::fprintf(stderr, "failed to read PPM image %s\n", image_path.c_str());
    return 2;
  }

  llama_backend_init();
  mtmd_log_set(nullptr, nullptr);

  // The text model supplies the vocab and projection dim to mtmd; it is
  // mmap-ed, so only the header and metadata are touched on CPU.
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  llama_model* text_model = llama_model_load_from_file(model_path.c_str(), mp);
  if (text_model == nullptr) {
    std::fprintf(stderr, "failed to load text model %s\n", model_path.c_str());
    return 1;
  }

  mtmd_context_params params = mtmd_context_params_default();
  params.use_gpu = false;
  params.print_timings = false;
  params.n_threads = 32;
  params.warmup = false;

  mtmd_context* ctx =
      mtmd_init_from_file(mmproj_path.c_str(), text_model, params);
  if (ctx == nullptr) {
    std::fprintf(stderr, "mtmd_init_from_file failed\n");
    return 1;
  }

  mtmd_bitmap* bitmap =
      mtmd_bitmap_init(static_cast<uint32_t>(img.width),
                       static_cast<uint32_t>(img.height), img.rgb.data());
  if (bitmap == nullptr) {
    std::fprintf(stderr, "mtmd_bitmap_init failed\n");
    mtmd_free(ctx);
    return 1;
  }

  mtmd_input_part part{};
  part.bitmap = bitmap;
  const mtmd_input_part* parts[] = {&part};
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  if (mtmd_tokenize_from_parts(ctx, chunks, parts, 1, /*add_special=*/false) !=
      0) {
    std::fprintf(stderr, "mtmd_tokenize_from_parts failed\n");
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    mtmd_free(ctx);
    return 1;
  }

  // mtmd_tokenize_from_parts emits text framing chunks around the image chunk
  // (e.g. <|vision_start|>, image, <|vision_end|>). Find the image chunk.
  const mtmd_input_chunk* chunk = nullptr;
  for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
    const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
    if (mtmd_input_chunk_get_tokens_image(c) != nullptr) {
      chunk = c;
      break;
    }
  }
  if (chunk == nullptr) {
    std::fprintf(stderr, "no image chunk produced\n");
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    mtmd_free(ctx);
    return 1;
  }
  const mtmd_image_tokens* image_tokens =
      mtmd_input_chunk_get_tokens_image(chunk);

  const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
  const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk);

  if (mtmd_encode_chunk(ctx, chunk) != 0) {
    std::fprintf(stderr, "mtmd_encode_chunk failed\n");
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    mtmd_free(ctx);
    return 1;
  }

  const float* embd = mtmd_get_output_embd(ctx);
  if (embd == nullptr) {
    std::fprintf(stderr, "mtmd_get_output_embd returned null\n");
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    mtmd_free(ctx);
    return 1;
  }

  std::filesystem::create_directories(out_dir);

  const int embd_dim = llama_model_n_embd_inp(text_model);
  {
    std::ofstream out(out_dir + "/embeddings.f32", std::ios::binary);
    out.write(
        reinterpret_cast<const char*>(embd),
        static_cast<std::streamsize>(n_tokens * embd_dim * sizeof(float)));
  }
  {
    std::ofstream out(out_dir + "/positions.tsv");
    for (size_t i = 0; i < n_tokens; ++i) {
      const mtmd_decoder_pos pos = mtmd_image_tokens_get_decoder_pos(
          image_tokens, /*pos_0=*/0, static_cast<llama_pos>(i));
      out << i << '\t' << pos.t << '\t' << pos.x << '\t' << pos.y << '\n';
    }
  }
  {
    std::ofstream out(out_dir + "/meta.txt");
    out << "n_embd\t" << embd_dim << "\n";
    out << "n_tokens\t" << n_tokens << "\n";
    out << "n_pos\t" << n_pos << "\n";
    out << "image_width\t" << img.width << "\n";
    out << "image_height\t" << img.height << "\n";
  }

  std::fprintf(stderr, "wrote %zu tokens x %d dims to %s\n", n_tokens, embd_dim,
               out_dir.c_str());

  mtmd_input_chunks_free(chunks);
  mtmd_bitmap_free(bitmap);
  mtmd_free(ctx);
  llama_model_free(text_model);
  llama_backend_free();
  return 0;
}
