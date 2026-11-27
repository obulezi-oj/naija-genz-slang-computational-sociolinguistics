# ==============================================================================
# Title: Q1 Journal-Grade ML, Deep Learning, STM & Ensemble Analysis
# Theoretical Anchor: Nkwuda & Ik-Iloanusi (Labovian Variation & Gricean Pragmatics)
# Output Directory: C:\Users\Dr. O. J. Obulezi\Documents\R projects\genZ
# ==============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(data.table)
  library(tidytext)
  library(stringr)
  library(stringi)
  library(tidymodels)
  library(ranger)
  library(xgboost)
  library(lightgbm)
  library(glmnet)
  library(nnet)
  library(stacks)
  library(pROC)
  library(stm)
  library(syuzhet)
  library(ggrepel)
  library(patchwork)
  library(scales)
  library(arrow)
  library(jsonlite)
  library(curl)
})

set.seed(2026)

# Optional: Paste your Hugging Face Read Token here if using gated ahmadabdulnasir/naijaPidgin
# Leave as "" to automatically use open-access NaijaSenti (Pidgin) + GenZ Slang datasets
HF_TOKEN <- Sys.getenv("HF_TOKEN", unset = "")

# ------------------------------------------------------------------------------
# 0. DIRECTORY & EXPORT HELPERS
# ------------------------------------------------------------------------------
base_dir <- "C:/Users/Dr. O. J. Obulezi/Documents/R projects/genZ"
tbl_dir  <- file.path(base_dir, "tables_csv_q1")
plt_dir  <- file.path(base_dir, "plots_png_q1")

dir.create(base_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tbl_dir,  recursive = TRUE, showWarnings = FALSE)
dir.create(plt_dir,  recursive = TRUE, showWarnings = FALSE)

save_tbl <- function(df, filename) {
  path <- file.path(tbl_dir, filename)
  readr::write_csv(df, path)
  message("[SAVED TABLE] ", path)
}

save_plt <- function(plot_obj, filename, w = 10, h = 6.5) {
  path <- file.path(plt_dir, filename)
  ggsave(path, plot = plot_obj, width = w, height = h, dpi = 300, bg = "white")
  message("[SAVED PLOT]  ", path)
}

theme_pub <- theme_classic(base_size = 12) +
  theme(
    plot.title = element_blank(),
    plot.subtitle = element_blank(),
    legend.position = "bottom",
    strip.background = element_rect(fill = "grey95", color = "grey70"),
    strip.text = element_text(face = "bold")
  )

# ------------------------------------------------------------------------------
# 1. AUTHENTICATED OR OPEN-ACCESS REAL CORPUS INGESTION (USING CURL)
# ------------------------------------------------------------------------------
download_hf_parquet_auth <- function(repo_id, token = "") {
  api_url <- paste0("https://huggingface.co/api/datasets/", repo_id, "/parquet")
  h <- curl::new_handle()
  if (nzchar(token)) {
    curl::handle_setheaders(h, Authorization = paste("Bearer", token))
  }
  
  resp <- curl::curl_fetch_memory(api_url, handle = h)
  if (resp$status_code != 200) {
    stop("HTTP ", resp$status_code, " returned for ", repo_id)
  }
  
  pq_meta <- jsonlite::fromJSON(rawToChar(resp$content), simplifyVector = FALSE)
  parquet_urls <- unlist(pq_meta)
  parquet_urls <- parquet_urls[grepl("^https://.*\\.parquet$", parquet_urls)]
  if (length(parquet_urls) == 0) stop("No Parquet URLs found for ", repo_id)
  
  map_dfr(parquet_urls, function(u) {
    tmp <- tempfile(fileext = ".parquet")
    h_dl <- curl::new_handle()
    if (nzchar(token)) {
      curl::handle_setheaders(h_dl, Authorization = paste("Bearer", token))
    }
    curl::curl_download(u, destfile = tmp, handle = h_dl)
    part <- arrow::read_parquet(tmp) %>% as_tibble()
    unlink(tmp)
    part
  })
}

load_real_corpus <- function(dir_path, token = "") {
  local_files <- list.files(dir_path, pattern = "\\.(parquet|jsonl|json|csv)$", full.names = TRUE)
  local_files <- local_files[!grepl("naijaPidgin_cached|open_naija_genz_corpus", local_files)]
  
  if (length(local_files) > 0) {
    message("Found local dataset file(s): ", paste(basename(local_files), collapse = ", "))
    return(map_dfr(local_files, function(f) {
      ext <- tolower(tools::file_ext(f))
      if (ext == "parquet") return(arrow::read_parquet(f) %>% as_tibble())
      if (ext == "csv")     return(readr::read_csv(f, show_col_types = FALSE))
      if (ext %in% c("jsonl", "json")) return(jsonlite::stream_in(file(f), verbose = FALSE) %>% as_tibble())
    }))
  }
  
  if (nzchar(token)) {
    res <- tryCatch({
      message("Downloading authenticated dataset: ahmadabdulnasir/naijaPidgin...")
      df <- download_hf_parquet_auth("ahmadabdulnasir/naijaPidgin", token)
      arrow::write_parquet(df, file.path(dir_path, "naijaPidgin_real_corpus.parquet"))
      df
    }, error = function(e) {
      warning("Gated repo failed (", e$message, "). Falling back to open-access NaijaSenti + GenZ corpora...")
      NULL
    })
    if (!is.null(res)) return(res)
  }
  
  cache_open <- file.path(dir_path, "open_naija_genz_corpus.parquet")
  if (file.exists(cache_open)) {
    message("Loading cached open-access NaijaPidgin + GenZ corpus...")
    return(arrow::read_parquet(cache_open) %>% as_tibble())
  }
  
  message("Downloading open-access Nigerian Pidgin (NaijaSenti) & Gen Z Slang datasets...")
  
  base_gh <- "https://raw.githubusercontent.com/hausanlp/NaijaSenti/main/data/annotated_tweets/pcm"
  pcm_train <- readr::read_tsv(paste0(base_gh, "/train.tsv"), show_col_types = FALSE) %>% mutate(split = "train")
  pcm_dev   <- readr::read_tsv(paste0(base_gh, "/dev.tsv"),   show_col_types = FALSE) %>% mutate(split = "dev")
  pcm_test  <- readr::read_tsv(paste0(base_gh, "/test.tsv"),  show_col_types = FALSE) %>% mutate(split = "test")
  pcm_df <- bind_rows(pcm_train, pcm_dev, pcm_test) %>%
    rename(text = any_of(c("tweet", "text")), gold_sentiment = any_of(c("label", "sentiment"))) %>%
    mutate(source_corpus = "NaijaSenti_Pidgin", speaker_role = "Social_Media_Youth")
  
  genz_hf <- tryCatch({
    download_hf_parquet_auth("MLBtrio/genz-slang-dataset", token = "") %>%
      transmute(
        text = paste0(Slang, ": ", Description, " Example: ", Example),
        gold_sentiment = "neutral",
        split = "slang_lexicon",
        source_corpus = "GenZ_Slang_Corpus",
        speaker_role = "AI_Lexicon_Mediated"
      )
  }, error = function(e) tibble())
  
  combined_real <- bind_rows(pcm_df, genz_hf)
  arrow::write_parquet(combined_real, cache_open)
  message("Saved real open-access corpus (", nrow(combined_real), " rows) to: ", cache_open)
  return(combined_real)
}

raw_df <- load_real_corpus(base_dir, HF_TOKEN) %>% mutate(doc_id = row_number())

# Normalize schema whether multi-turn dialogue or social media utterance corpus
if ("messages" %in% names(raw_df) && is.list(raw_df$messages)) {
  turns_df <- raw_df %>%
    unnest(messages) %>%
    group_by(doc_id) %>%
    mutate(turn_id = row_number()) %>%
    ungroup() %>%
    rename(speaker_role = any_of(c("role", "from")),
           text = any_of(c("content", "value", "text")))
} else if ("conversations" %in% names(raw_df) && is.list(raw_df$conversations)) {
  turns_df <- raw_df %>%
    unnest(conversations) %>%
    group_by(doc_id) %>%
    mutate(turn_id = row_number()) %>%
    ungroup() %>%
    rename(speaker_role = any_of(c("from", "role")),
           text = any_of(c("value", "content", "text")))
} else {
  if (!"speaker_role" %in% names(raw_df)) raw_df$speaker_role <- "User_Human"
  if (!"text" %in% names(raw_df)) {
    char_cols <- names(raw_df)[sapply(raw_df, is.character)]
    raw_df$text <- raw_df[[char_cols[1]]]
  }
  turns_df <- raw_df %>% mutate(turn_id = 1L)
}

turns_df <- turns_df %>%
  mutate(
    speaker_role = case_when(
      str_detect(tolower(as.character(speaker_role)), "user|human|prompt|youth|social") ~ "Youth_Human_Discourse",
      str_detect(tolower(as.character(speaker_role)), "assistant|bot|gpt|ai|lexicon") ~ "AI_Mediated_Discourse",
      TRUE ~ "Youth_Human_Discourse"
    ),
    text_clean = text %>%
      as.character() %>%
      str_replace_all("@user|@\\w+|https?://\\S+", " ") %>%
      str_squish()
  ) %>%
  filter(!is.na(text_clean), nchar(text_clean) > 3)

message("Prepared ", nrow(turns_df), " empirical utterances for Q1 analysis.")

# ------------------------------------------------------------------------------
# 2. SOCIOLINGUISTIC, MORPHOLOGICAL & PRAGMATIC FEATURE ENGINEERING
# ------------------------------------------------------------------------------
lex_boldness <- c("fire", "goat", "slay", "ate", "aura", "rizz", "clock it", "flex", "unhinged", "periodt", "no gree", "ginger", "gbese")
lex_attire   <- c("meat pie", "glow up", "sauce", "drip", "fit", "steeze", "swag", "snatched", "fleek", "clean", "fresh")
lex_rel      <- c("tea", "no tea", "ghost", "lowkey", "vibe", "fumbled", "delulu", "bae", "situationship", "red flag", "crush", "love")
lex_tech     <- c("reset", "trending", "sus", "npc", "ratio", "brain rot", "receipts", "lore", "ai-speak", "fyp", "os", "app", "online")
pidgin_markers <- c("dey", "una", "abeg", "wahala", "sabi", "pikin", "abi", "sha", "sef", "oga", "na", "wey", "don", "go", "make", "wetin", "dem", "no", "wan", "dis", "dat")

all_slang <- unique(c(lex_boldness, lex_attire, lex_rel, lex_tech))
slang_regex <- paste0("\\b(", paste(all_slang, collapse = "|"), ")\\b")

count_hits <- function(txt, vocab) {
  pattern <- paste0("\\b(", paste(vocab, collapse = "|"), ")\\b")
  str_count(tolower(txt), pattern)
}

features_df <- turns_df %>%
  mutate(
    uid               = row_number(),
    char_len          = nchar(text_clean),
    word_count        = str_count(text_clean, "\\S+"),
    avg_word_len      = char_len / pmax(word_count, 1),
    ttr_lexical_div   = map_dbl(str_split(tolower(text_clean), "\\s+"), ~length(unique(.x)) / pmax(length(.x), 1)),
    excl_count        = str_count(text_clean, "!"),
    quest_count       = str_count(text_clean, "\\?"),
    upper_ratio       = str_count(text_clean, "[A-Z]") / pmax(char_len, 1),
    elongation_cnt    = str_count(tolower(text_clean), "([a-z])\\1{2,}"),
    reduplication_cnt = str_count(tolower(text_clean), "\\b([a-z]{2,})[-\\s]+\\1\\b"),
    emoji_cnt         = str_count(text_clean, "[\\p{Emoji_Presentation}\\p{Extended_Pictographic}]"),
    lex_sentiment     = syuzhet::get_sentiment(text_clean, method = "syuzhet"),
    
    hits_boldness     = count_hits(text_clean, lex_boldness),
    hits_attire       = count_hits(text_clean, lex_attire),
    hits_rel          = count_hits(text_clean, lex_rel),
    hits_tech         = count_hits(text_clean, lex_tech),
    hits_pidgin       = count_hits(text_clean, pidgin_markers),
    
    total_slang_hits  = hits_boldness + hits_attire + hits_rel + hits_tech,
    slang_density     = total_slang_hits / pmax(word_count, 1),
    pidgin_density    = hits_pidgin / pmax(word_count, 1),
    
    code_switch_entropy = {
      p1 <- pmax(hits_pidgin / pmax(word_count, 1), 1e-6)
      p2 <- pmax(total_slang_hits / pmax(word_count, 1), 1e-6)
      p3 <- pmax(1 - p1 - p2, 1e-6)
      -(p1 * log2(p1) + p2 * log2(p2) + p3 * log2(p3))
    },
    
    text_masked = str_replace_all(tolower(text_clean), slang_regex, "SLANGMASK"),
    
    thematic_domain = case_when(
      hits_boldness >= pmax(hits_attire, hits_rel, hits_tech) & hits_boldness > 0 ~ "Boldness",
      hits_attire   >= pmax(hits_boldness, hits_rel, hits_tech) & hits_attire > 0 ~ "Attire",
      hits_rel      >= pmax(hits_boldness, hits_attire, hits_tech) & hits_rel > 0 ~ "Relationships",
      hits_tech     >= pmax(hits_boldness, hits_attire, hits_rel) & hits_tech > 0 ~ "Technology",
      pidgin_density > 0.10 ~ "Naija_Pidgin_General",
      TRUE ~ "Standard_Register"
    )
  )

# ------------------------------------------------------------------------------
# 3. DEFINE LEAK-FREE EMPIRICAL TARGET VARIABLE
# ------------------------------------------------------------------------------
has_multiturn <- n_distinct(features_df$speaker_role) > 1 && any(features_df$turn_id > 1)

if (has_multiturn) {
  model_base <- features_df %>%
    arrange(doc_id, turn_id) %>%
    group_by(doc_id) %>%
    mutate(next_pidgin = lead(pidgin_density), next_slang = lead(total_slang_hits)) %>%
    ungroup() %>%
    filter(speaker_role == "Youth_Human_Discourse", !is.na(next_pidgin)) %>%
    mutate(
      target_class = factor(
        ifelse(next_pidgin > median(next_pidgin) | next_slang > 0, "Target_Positive", "Target_Negative"),
        levels = c("Target_Positive", "Target_Negative")
      )
    )
  task_label <- "AI_Vernacular_Accommodation"
} else if ("gold_sentiment" %in% names(features_df) && any(!is.na(features_df$gold_sentiment))) {
  model_base <- features_df %>%
    filter(tolower(as.character(gold_sentiment)) %in% c("positive", "negative")) %>%
    mutate(
      target_class = factor(
        ifelse(tolower(as.character(gold_sentiment)) == "positive", "Target_Positive", "Target_Negative"),
        levels = c("Target_Positive", "Target_Negative")
      )
    )
  task_label <- "Pragmatic_Stance_Polarity_HumanAnnotated"
} else {
  model_base <- features_df %>%
    mutate(
      target_class = factor(
        ifelse(thematic_domain %in% c("Boldness", "Attire", "Relationships", "Technology"),
               "Target_Positive", "Target_Negative"),
        levels = c("Target_Positive", "Target_Negative")
      )
    )
  task_label <- "Masked_Context_Slang_Domain_Inference"
}

message("Modeling Task: ", task_label, " | N = ", nrow(model_base),
        " | Positive Class Rate: ", round(mean(model_base$target_class == "Target_Positive") * 100, 1), "%")

# ------------------------------------------------------------------------------
# 4. EXPORT DESCRIPTIVE, INFERENTIAL & STM TOPIC TABLES (TABLES 01 - 06)
# ------------------------------------------------------------------------------
t01_summary <- features_df %>%
  summarise(
    total_utterances = n(),
    mean_words = round(mean(word_count), 2),
    sd_words = round(sd(word_count), 2),
    mean_ttr = round(mean(ttr_lexical_div), 4),
    mean_pidgin_density = round(mean(pidgin_density), 4),
    mean_slang_density = round(mean(slang_density), 4),
    mean_cs_entropy = round(mean(code_switch_entropy), 4),
    pct_with_elongation = round(mean(elongation_cnt > 0) * 100, 2)
  )
save_tbl(t01_summary, "01_real_corpus_overview_summary.csv")

t02_domain_profile <- features_df %>%
  group_by(thematic_domain) %>%
  summarise(
    n_utterances = n(),
    pct_corpus = round(n() / nrow(features_df) * 100, 2),
    mean_words = round(mean(word_count), 2),
    mean_pidgin_density = round(mean(pidgin_density), 4),
    mean_slang_density = round(mean(slang_density), 4),
    mean_cs_entropy = round(mean(code_switch_entropy), 4),
    mean_lex_sentiment = round(mean(lex_sentiment), 4),
    .groups = "drop"
  ) %>% arrange(desc(n_utterances))
save_tbl(t02_domain_profile, "02_thematic_domain_sociolinguistic_profile.csv")

kw_entropy <- kruskal.test(code_switch_entropy ~ thematic_domain, data = features_df)
kw_pidgin  <- kruskal.test(pidgin_density ~ thematic_domain, data = features_df)
kw_sent    <- kruskal.test(lex_sentiment ~ thematic_domain, data = features_df)

t03_inferential <- tibble(
  Linguistic_Metric = c("Code_Switch_Shannon_Entropy", "Nigerian_Pidgin_Density", "Pragmatic_Sentiment_Polarity"),
  Test_Statistic_Chi2 = round(c(kw_entropy$statistic, kw_pidgin$statistic, kw_sent$statistic), 4),
  df = c(kw_entropy$parameter, kw_pidgin$parameter, kw_sent$parameter),
  p_value = signif(c(kw_entropy$p.value, kw_pidgin$p.value, kw_sent$p.value), 4)
)
save_tbl(t03_inferential, "03_kruskal_wallis_domain_significance_tests.csv")

all_seeds <- unique(c(lex_boldness, lex_attire, lex_rel, lex_tech, pidgin_markers))
t04_seed_freq <- tibble(term = all_seeds) %>%
  mutate(
    category = case_when(
      term %in% lex_boldness ~ "Boldness",
      term %in% lex_attire ~ "Attire",
      term %in% lex_rel ~ "Relationships",
      term %in% lex_tech ~ "Technology",
      TRUE ~ "Nigerian_Pidgin_Core"
    ),
    observed_mentions = map_int(term, ~sum(count_hits(features_df$text_clean, .x))),
    pct_utterances = round(map_dbl(term, ~mean(count_hits(features_df$text_clean, .x) > 0)) * 100, 3)
  ) %>%
  arrange(desc(observed_mentions))
save_tbl(t04_seed_freq, "04_empirical_lexicon_and_pidgin_frequencies.csv")

# Table 05: Structural Topic Model (STM, K = 6) with explicit vocab alignment via prepDocuments
message("Fitting Structural Topic Model (STM, K = 6 topics)...")
stm_sub <- features_df %>%
  slice_sample(n = min(5000, nrow(features_df))) %>%
  mutate(stm_doc_id = row_number())

stm_tokens <- stm_sub %>%
  select(stm_doc_id, text_clean) %>%
  unnest_tokens(word, text_clean) %>%
  filter(!word %in% stop_words$word, str_detect(word, "^[a-z']+$"), nchar(word) >= 3) %>%
  add_count(word) %>%
  filter(n >= 5) %>%
  count(stm_doc_id, word)

valid_docs <- sort(unique(stm_tokens$stm_doc_id))
stm_meta <- stm_sub %>%
  filter(stm_doc_id %in% valid_docs) %>%
  arrange(stm_doc_id) %>%
  select(pidgin_density, code_switch_entropy)

stm_sparse <- stm_tokens %>%
  mutate(stm_doc_id = factor(stm_doc_id, levels = valid_docs)) %>%
  cast_sparse(stm_doc_id, word, n)

stm_corpus <- stm::readCorpus(stm_sparse, type = "Matrix")
stm_prepped <- stm::prepDocuments(
  documents = stm_corpus$documents,
  vocab     = colnames(stm_sparse),
  meta      = stm_meta,
  verbose   = FALSE
)

stm_fit <- stm::stm(
  documents  = stm_prepped$documents,
  vocab      = stm_prepped$vocab,
  K          = 6,
  prevalence = ~ pidgin_density + code_switch_entropy,
  data       = stm_prepped$meta,
  max.em.its = 30,
  verbose    = FALSE
)

stm_labels <- labelTopics(stm_fit, n = 8)
t05_stm_topics <- tibble(
  Topic = paste0("Topic_", 1:6),
  Top_Prob_Words = apply(stm_labels$prob, 1, paste, collapse = ", "),
  Top_FREX_Words = apply(stm_labels$frex, 1, paste, collapse = ", ")
)
save_tbl(t05_stm_topics, "05_structural_topic_model_frex_terms.csv")

t06_masked_tfidf <- features_df %>%
  select(thematic_domain, text_masked) %>%
  unnest_tokens(word, text_masked) %>%
  filter(!word %in% stop_words$word, word != "slangmask", str_detect(word, "^[a-z']+$"), nchar(word) >= 3) %>%
  count(thematic_domain, word, sort = TRUE) %>%
  bind_tf_idf(word, thematic_domain, n) %>%
  group_by(thematic_domain) %>%
  slice_max(tf_idf, n = 10, with_ties = FALSE) %>%
  ungroup()
save_tbl(t06_masked_tfidf, "06_masked_context_tfidf_by_domain.csv")

# ------------------------------------------------------------------------------
# 5. EXPLORATORY & SOCIOLINGUISTIC PLOTS (PLOTS 01 - 05)
# ------------------------------------------------------------------------------
p01 <- ggplot(features_df %>% filter(word_count <= 80), aes(x = word_count, fill = thematic_domain)) +
  geom_density(alpha = 0.45) +
  labs(title = "", subtitle = "", main = "", x = "Utterance Length (Words)", y = "Density", fill = "Domain") +
  theme_pub
save_plt(p01, "01_utterance_length_by_domain.png")

p02 <- ggplot(features_df, aes(x = reorder(thematic_domain, code_switch_entropy, FUN = median),
                               y = code_switch_entropy, fill = thematic_domain)) +
  geom_violin(trim = FALSE, alpha = 0.6, show.legend = FALSE) +
  geom_boxplot(width = 0.15, fill = "white", outlier.shape = NA) +
  coord_flip() +
  labs(title = "", subtitle = "", main = "",
       x = "Thematic Domain", y = "Code-Switching Shannon Entropy (Bits)") +
  theme_pub
save_plt(p02, "02_code_switch_entropy_by_domain.png")

p03 <- ggplot(features_df %>% slice_sample(n = min(3500, nrow(features_df))),
              aes(x = pidgin_density, y = lex_sentiment, color = thematic_domain)) +
  geom_jitter(alpha = 0.45, width = 0.01, height = 0.05) +
  geom_smooth(method = "loess", se = FALSE, color = "black", linewidth = 0.8) +
  labs(title = "", subtitle = "", main = "",
       x = "Nigerian Pidgin Density", y = "Pragmatic Sentiment Polarity", color = "Domain") +
  theme_pub
save_plt(p03, "03_pidgin_density_vs_sentiment.png")

p04 <- t04_seed_freq %>%
  filter(observed_mentions > 0) %>%
  slice_max(observed_mentions, n = 22) %>%
  ggplot(aes(x = reorder(term, observed_mentions), y = observed_mentions, fill = category)) +
  geom_col() +
  coord_flip() +
  labs(title = "", subtitle = "", main = "", x = "Lexical Item", y = "Empirical Frequency", fill = "Category") +
  theme_pub
save_plt(p04, "04_empirical_lexicon_frequencies.png")

p05 <- ggplot(t06_masked_tfidf %>% group_by(thematic_domain) %>% slice_max(tf_idf, n = 6),
              aes(x = reorder_within(word, tf_idf, thematic_domain), y = tf_idf, fill = thematic_domain)) +
  geom_col(show.legend = FALSE) +
  scale_x_reordered() +
  facet_wrap(~thematic_domain, scales = "free") +
  coord_flip() +
  labs(title = "", subtitle = "", main = "", x = NULL, y = "Masked-Context TF-IDF") +
  theme_pub
save_plt(p05, "05_masked_context_tfidf_facets.png", w = 12, h = 8)

# ------------------------------------------------------------------------------
# 6. LEAK-FREE ML, DEEP LEARNING & ENSEMBLE MODELING
# ------------------------------------------------------------------------------
message("Building Word + Character-Ngram + Stylometric feature matrix...")

model_df <- model_base %>%
  slice_sample(n = min(8000, nrow(model_base))) %>%
  mutate(pair_uid = row_number())

top_words <- model_df %>%
  select(pair_uid, text_masked) %>%
  unnest_tokens(word, text_masked) %>%
  filter(!word %in% stop_words$word, word != "slangmask", str_detect(word, "^[a-z']+$"), nchar(word) >= 2) %>%
  count(word, sort = TRUE) %>%
  slice_head(n = 220) %>%
  pull(word)

word_tfidf <- model_df %>%
  select(pair_uid, text_masked) %>%
  unnest_tokens(word, text_masked) %>%
  filter(word %in% top_words) %>%
  count(pair_uid, word) %>%
  bind_tf_idf(word, pair_uid, n) %>%
  mutate(feat = paste0("w_", make.names(word))) %>%
  select(pair_uid, feat, tf_idf) %>%
  pivot_wider(names_from = feat, values_from = tf_idf, values_fill = 0)

top_char3 <- model_df %>%
  select(pair_uid, text_masked) %>%
  unnest_character_shingles(cgram, text_masked, n = 3) %>%
  count(cgram, sort = TRUE) %>%
  slice_head(n = 160) %>%
  pull(cgram)

char_tfidf <- model_df %>%
  select(pair_uid, text_masked) %>%
  unnest_character_shingles(cgram, text_masked, n = 3) %>%
  filter(cgram %in% top_char3) %>%
  count(pair_uid, cgram) %>%
  bind_tf_idf(cgram, pair_uid, n) %>%
  mutate(feat = paste0("c3_", make.names(cgram))) %>%
  select(pair_uid, feat, tf_idf) %>%
  pivot_wider(names_from = feat, values_from = tf_idf, values_fill = 0)

full_matrix_df <- model_df %>%
  select(pair_uid, text_clean, target_class,
         char_len, word_count, avg_word_len, ttr_lexical_div,
         excl_count, quest_count, upper_ratio, elongation_cnt,
         reduplication_cnt, emoji_cnt, pidgin_density, slang_density,
         code_switch_entropy) %>%
  left_join(word_tfidf, by = "pair_uid") %>%
  left_join(char_tfidf, by = "pair_uid") %>%
  mutate(across(starts_with(c("w_", "c3_")), ~replace_na(.x, 0)))

split_obj  <- initial_split(full_matrix_df, prop = 0.80, strata = target_class)
train_data <- training(split_obj)
test_data  <- testing(split_obj)

folds <- vfold_cv(train_data, v = 5, strata = target_class)

rec_spec <- recipe(target_class ~ ., data = train_data) %>%
  update_role(pair_uid, text_clean, new_role = "id") %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

spec_glmnet <- logistic_reg(penalty = 0.02, mixture = 0.5) %>% set_engine("glmnet") %>% set_mode("classification")
spec_rf     <- rand_forest(trees = 350, mtry = 25, min_n = 5) %>% set_engine("ranger", importance = "permutation") %>% set_mode("classification")
spec_xgb    <- boost_tree(trees = 350, tree_depth = 5, learn_rate = 0.03) %>% set_engine("xgboost") %>% set_mode("classification")
spec_mlp    <- mlp(hidden_units = 64, penalty = 0.05, epochs = 40) %>% set_engine("nnet", MaxNWts = 60000) %>% set_mode("classification")

ctrl_stack <- control_stack_resamples()

wf_glmnet <- workflow() %>% add_recipe(rec_spec) %>% add_model(spec_glmnet)
wf_rf     <- workflow() %>% add_recipe(rec_spec) %>% add_model(spec_rf)
wf_xgb    <- workflow() %>% add_recipe(rec_spec) %>% add_model(spec_xgb)
wf_mlp    <- workflow() %>% add_recipe(rec_spec) %>% add_model(spec_mlp)

res_glmnet <- fit_resamples(wf_glmnet, folds, metrics = metric_set(roc_auc, accuracy, f_meas), control = ctrl_stack)
res_rf     <- fit_resamples(wf_rf,     folds, metrics = metric_set(roc_auc, accuracy, f_meas), control = ctrl_stack)
res_xgb    <- fit_resamples(wf_xgb,    folds, metrics = metric_set(roc_auc, accuracy, f_meas), control = ctrl_stack)
res_mlp    <- fit_resamples(wf_mlp,    folds, metrics = metric_set(roc_auc, accuracy, f_meas), control = ctrl_stack)

t07_cv <- bind_rows(
  collect_metrics(res_glmnet) %>% mutate(Model = "ElasticNet"),
  collect_metrics(res_rf)     %>% mutate(Model = "Random_Forest"),
  collect_metrics(res_xgb)    %>% mutate(Model = "XGBoost"),
  collect_metrics(res_mlp)    %>% mutate(Model = "Shallow_MLP")
)
save_tbl(t07_cv, "07_5fold_cv_base_learners.csv")

stack_ens <- stacks() %>%
  add_candidates(res_glmnet) %>%
  add_candidates(res_rf) %>%
  add_candidates(res_xgb) %>%
  add_candidates(res_mlp) %>%
  blend_predictions(penalty = 10^(-3:-1)) %>%
  fit_members()

t08_weights <- autoplot(stack_ens, type = "weights")$data
save_tbl(t08_weights, "08_stacking_meta_learner_weights.csv")

fit_glmnet <- fit(wf_glmnet, train_data)
fit_rf     <- fit(wf_rf,     train_data)
fit_xgb    <- fit(wf_xgb,    train_data)
fit_mlp    <- fit(wf_mlp,    train_data)

# LightGBM & Pure-R Deep 3-Layer Neural Network (Adam + Dropout + L2)
prep_rec <- prep(rec_spec, training = train_data)
x_tr <- bake(prep_rec, new_data = train_data) %>% select(-target_class, -pair_uid, -text_clean) %>% as.matrix()
x_te <- bake(prep_rec, new_data = test_data)  %>% select(-target_class, -pair_uid, -text_clean) %>% as.matrix()

y_tr <- ifelse(train_data$target_class == "Target_Positive", 1, 0)
y_te <- ifelse(test_data$target_class == "Target_Positive", 1, 0)

dtrain_lgb <- lgb.Dataset(data = x_tr, label = y_tr)
fit_lgb <- lgb.train(
  params = list(objective = "binary", metric = "auc", learning_rate = 0.03,
                num_leaves = 31, feature_fraction = 0.75, bagging_fraction = 0.8, verbose = -1),
  data = dtrain_lgb, nrounds = 300, verbose = -1
)
prob_lgb <- predict(fit_lgb, x_te)

train_deep_dnn <- function(X_tr, y_tr, X_val, y_val, epochs = 30, batch_size = 64, lr = 0.0015, drop_rate = 0.30, l2 = 5e-4) {
  d_in <- ncol(X_tr); h1 <- 128L; h2 <- 64L; h3 <- 32L
  W1 <- matrix(rnorm(d_in * h1, 0, sqrt(2 / d_in)), d_in, h1); b1 <- rep(0, h1)
  W2 <- matrix(rnorm(h1 * h2, 0, sqrt(2 / h1)), h1, h2);       b2 <- rep(0, h2)
  W3 <- matrix(rnorm(h2 * h3, 0, sqrt(2 / h2)), h2, h3);       b3 <- rep(0, h3)
  W4 <- matrix(rnorm(h3 * 1L, 0, sqrt(2 / h3)), h3, 1L);       b4 <- 0
  
  params <- list(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3, W4=W4, b4=b4)
  m <- lapply(params, `*`, 0); v <- lapply(params, `*`, 0)
  sigmoid <- function(z) 1 / (1 + exp(-pmax(pmin(z, 30), -30)))
  relu    <- function(z) pmax(0, z)
  
  forward_pass <- function(X, train_mode = FALSE) {
    nr <- nrow(X)
    z1 <- matrix(sweep(X %*% params$W1, 2, params$b1, "+"), nrow = nr, ncol = h1)
    a1 <- matrix(relu(z1), nrow = nr, ncol = h1)
    if (train_mode) { mask1 <- matrix(rbinom(nr * h1, 1, 1 - drop_rate), nr, h1) / (1 - drop_rate); a1 <- a1 * mask1 } else mask1 <- NULL
    
    z2 <- matrix(sweep(a1 %*% params$W2, 2, params$b2, "+"), nrow = nr, ncol = h2)
    a2 <- matrix(relu(z2), nrow = nr, ncol = h2)
    if (train_mode) { mask2 <- matrix(rbinom(nr * h2, 1, 1 - drop_rate), nr, h2) / (1 - drop_rate); a2 <- a2 * mask2 } else mask2 <- NULL
    
    z3 <- matrix(sweep(a2 %*% params$W3, 2, params$b3, "+"), nrow = nr, ncol = h3)
    a3 <- matrix(relu(z3), nrow = nr, ncol = h3)
    
    z4 <- as.numeric(a3 %*% params$W4) + params$b4
    list(z1=z1, a1=a1, mask1=mask1, z2=z2, a2=a2, mask2=mask2, z3=z3, a3=a3, p=sigmoid(z4))
  }
  
  history <- tibble(epoch = integer(), train_loss = numeric(), val_loss = numeric(), val_auc = numeric())
  n <- nrow(X_tr); t_step <- 0
  for (ep in 1:epochs) {
    idx_perm <- sample(n); batch_losses <- c()
    for (s in seq(1, n, by = batch_size)) {
      e <- min(s + batch_size - 1, n); b_idx <- idx_perm[s:e]
      Xb <- X_tr[b_idx, , drop = FALSE]; yb <- y_tr[b_idx]; nb <- length(yb)
      fp <- forward_pass(Xb, TRUE)
      loss <- -mean(yb * log(fp$p + 1e-7) + (1 - yb) * log(1 - fp$p + 1e-7))
      batch_losses <- c(batch_losses, loss)
      
      dz4 <- matrix((fp$p - yb) / nb, nrow = nb, ncol = 1L)
      dW4 <- t(fp$a3) %*% dz4 + l2 * params$W4; db4 <- sum(dz4)
      da3 <- dz4 %*% t(params$W4); dz3 <- matrix(da3 * (fp$z3 > 0), nb, h3)
      dW3 <- t(fp$a2) %*% dz3 + l2 * params$W3; db3 <- colSums(dz3)
      da2 <- (dz3 %*% t(params$W3)) * fp$mask2; dz2 <- matrix(da2 * (fp$z2 > 0), nb, h2)
      dW2 <- t(fp$a1) %*% dz2 + l2 * params$W2; db2 <- colSums(dz2)
      da1 <- (dz2 %*% t(params$W2)) * fp$mask1; dz1 <- matrix(da1 * (fp$z1 > 0), nb, h1)
      dW1 <- t(Xb) %*% dz1 + l2 * params$W1; db1 <- colSums(dz1)
      
      grads <- list(W1=dW1, b1=db1, W2=dW2, b2=db2, W3=dW3, b3=db3, W4=dW4, b4=db4)
      t_step <- t_step + 1
      for (nm in names(params)) {
        m[[nm]] <- 0.9 * m[[nm]] + 0.1 * grads[[nm]]
        v[[nm]] <- 0.999 * v[[nm]] + 0.001 * (grads[[nm]]^2)
        params[[nm]] <- params[[nm]] - lr * (m[[nm]] / (1 - 0.9^t_step)) / (sqrt(v[[nm]] / (1 - 0.999^t_step)) + 1e-8)
      }
    }
    val_fp <- forward_pass(X_val, FALSE)
    val_loss <- -mean(y_val * log(val_fp$p + 1e-7) + (1 - y_val) * log(1 - val_fp$p + 1e-7))
    val_auc  <- as.numeric(pROC::auc(y_val, val_fp$p, quiet = TRUE))
    history <- bind_rows(history, tibble(epoch = ep, train_loss = round(mean(batch_losses), 4),
                                         val_loss = round(val_loss, 4), val_auc = round(val_auc, 4)))
  }
  list(probs = forward_pass(X_val, FALSE)$p, history = history)
}

dnn_out <- train_deep_dnn(x_tr, y_tr, x_te, y_te, epochs = 30)
save_tbl(dnn_out$history, "09_deep_3layer_dnn_learning_curve.csv")

# ------------------------------------------------------------------------------
# 7. TEST SET BENCHMARKS, DELONG & MCNEMAR HYPOTHESIS TESTS & SHAP IMPORTANCE
# ------------------------------------------------------------------------------
prob_glmnet <- predict(fit_glmnet, test_data, type = "prob")$.pred_Target_Positive
prob_rf     <- predict(fit_rf,     test_data, type = "prob")$.pred_Target_Positive
prob_xgb    <- predict(fit_xgb,    test_data, type = "prob")$.pred_Target_Positive
prob_mlp    <- predict(fit_mlp,    test_data, type = "prob")$.pred_Target_Positive
prob_stack  <- predict(stack_ens,  test_data, type = "prob")$.pred_Target_Positive
prob_lgb    <- prob_lgb
prob_dnn    <- dnn_out$probs

prob_super_ens <- 0.40 * prob_stack + 0.30 * prob_lgb + 0.30 * prob_dnn

preds_df <- tibble(
  actual_class    = test_data$target_class,
  actual_num      = y_te,
  ElasticNet      = prob_glmnet,
  Random_Forest   = prob_rf,
  XGBoost         = prob_xgb,
  LightGBM        = prob_lgb,
  Shallow_MLP     = prob_mlp,
  Stacked_ML_Ens  = prob_stack,
  Deep_3Layer_DNN = prob_dnn,
  ML_DL_Super_Ens = prob_super_ens
)

model_cols <- c("ElasticNet", "Random_Forest", "XGBoost", "LightGBM", "Shallow_MLP",
                "Stacked_ML_Ens", "Deep_3Layer_DNN", "ML_DL_Super_Ens")

t10_benchmarks <- map_dfr(model_cols, function(m) {
  p <- preds_df[[m]]
  cls <- factor(ifelse(p >= 0.5, "Target_Positive", "Target_Negative"),
                levels = c("Target_Positive", "Target_Negative"))
  r <- pROC::roc(preds_df$actual_num, p, quiet = TRUE)
  ci_vals <- as.numeric(pROC::ci.auc(r, quiet = TRUE))
  tibble(
    Model = m,
    ROC_AUC = round(ci_vals[2], 4),
    AUC_95CI_Low = round(ci_vals[1], 4),
    AUC_95CI_High = round(ci_vals[3], 4),
    Accuracy = round(accuracy_vec(preds_df$actual_class, cls), 4),
    Precision = round(precision_vec(preds_df$actual_class, cls), 4),
    Recall = round(recall_vec(preds_df$actual_class, cls), 4),
    F1_Score = round(f_meas_vec(preds_df$actual_class, cls), 4),
    Brier_Score = round(mean((p - preds_df$actual_num)^2), 4)
  )
}) %>% arrange(desc(ROC_AUC))
save_tbl(t10_benchmarks, "10_test_benchmarks_with_95ci.csv")

# Table 11: Formal Pairwise Statistical Significance Tests (DeLong AUC & McNemar)
roc_super <- pROC::roc(preds_df$actual_num, preds_df$ML_DL_Super_Ens, quiet = TRUE)
pred_super_bin <- ifelse(preds_df$ML_DL_Super_Ens >= 0.5, 1, 0)

t11_stat_tests <- map_dfr(setdiff(model_cols, "ML_DL_Super_Ens"), function(m) {
  roc_base <- pROC::roc(preds_df$actual_num, preds_df[[m]], quiet = TRUE)
  delong <- pROC::roc.test(roc_super, roc_base, method = "delong", quiet = TRUE)
  
  pred_base_bin <- ifelse(preds_df[[m]] >= 0.5, 1, 0)
  mcn <- mcnemar.test(table(pred_super_bin == preds_df$actual_num, pred_base_bin == preds_df$actual_num))
  
  tibble(
    Comparison = paste("ML_DL_Super_Ens vs.", m),
    AUC_Diff = round(as.numeric(pROC::auc(roc_super) - pROC::auc(roc_base)), 4),
    DeLong_Z = round(as.numeric(delong$statistic), 4),
    DeLong_p_value = signif(delong$p.value, 4),
    McNemar_Chi2 = round(as.numeric(mcn$statistic), 4),
    McNemar_p_value = signif(mcn$p.value, 4)
  )
})
save_tbl(t11_stat_tests, "11_delong_and_mcnemar_significance_tests.csv")

# Table 12: SHAP-Style Directional Marginal Contributions (LightGBM Tree Contributions)
shap_mat <- predict(fit_lgb, x_te, type = "contrib")
colnames(shap_mat) <- c(colnames(x_te), "BIAS")
t12_shap <- tibble(
  Feature = colnames(x_te),
  Mean_Abs_SHAP = round(colMeans(abs(shap_mat[, -ncol(shap_mat)])), 5),
  Mean_Signed_SHAP_Positive = round(colMeans(shap_mat[y_te == 1, -ncol(shap_mat)]), 5)
) %>% arrange(desc(Mean_Abs_SHAP)) %>% slice_head(n = 35)
save_tbl(t12_shap, "12_lightgbm_shap_directional_importance.csv")

t13_cal <- preds_df %>%
  mutate(bin = ntile(ML_DL_Super_Ens, 10)) %>%
  group_by(bin) %>%
  summarise(
    n = n(),
    mean_pred = round(mean(ML_DL_Super_Ens), 4),
    obs_rate  = round(mean(actual_num), 4),
    abs_cal_err = round(abs(mean_pred - obs_rate), 4),
    .groups = "drop"
  )
save_tbl(t13_cal, "13_super_ensemble_calibration.csv")

t14_corr <- preds_df %>% select(all_of(model_cols)) %>% cor() %>% as.data.frame() %>% rownames_to_column("Model")
save_tbl(t14_corr, "14_ensemble_prediction_correlations.csv")

t15_errors <- bind_cols(test_data %>% select(text_clean, pidgin_density, slang_density, code_switch_entropy), preds_df) %>%
  mutate(abs_err = abs(actual_num - ML_DL_Super_Ens)) %>%
  arrange(desc(abs_err)) %>%
  slice_head(n = 50)
save_tbl(t15_errors, "15_top50_qualitative_error_audit.csv")

# ------------------------------------------------------------------------------
# 8. GENERATE PUBLICATION PLOTS 06 - 15 (ALL WITH BLANK TITLES/SUBTITLES)
# ------------------------------------------------------------------------------
p06 <- ggplot(t07_cv, aes(x = Model, y = mean, fill = Model)) +
  geom_col(show.legend = FALSE) +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err), width = 0.2) +
  facet_wrap(~.metric, scales = "free_y") +
  labs(title = "", subtitle = "", main = "", x = NULL, y = "5-Fold CV Mean (± SE)") +
  theme_pub + theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_plt(p06, "06_cv_base_learners.png")

p07 <- autoplot(stack_ens, type = "weights") +
  labs(title = "", subtitle = "", main = "") + theme_pub
save_plt(p07, "07_stacking_weights.png")

p08_a <- ggplot(dnn_out$history, aes(x = epoch)) +
  geom_line(aes(y = train_loss, color = "Train Loss"), linewidth = 1) +
  geom_line(aes(y = val_loss, color = "Validation Loss"), linewidth = 1) +
  labs(title = "", subtitle = "", main = "", x = "Epoch", y = "BCE Loss", color = NULL) + theme_pub

p08_b <- ggplot(dnn_out$history, aes(x = epoch, y = val_auc)) +
  geom_line(color = "#1b9e77", linewidth = 1) +
  geom_point(color = "#1b9e77", size = 2) +
  labs(title = "", subtitle = "", main = "", x = "Epoch", y = "Validation ROC-AUC") + theme_pub

save_plt((p08_a + p08_b) + plot_annotation(title = "", subtitle = ""), "08_deep_dnn_learning_curves.png", w = 12, h = 5.5)

roc_long <- map_dfr(model_cols, function(m) {
  r <- pROC::roc(preds_df$actual_num, preds_df[[m]], quiet = TRUE)
  tibble(Model = paste0(m, " (AUC=", round(as.numeric(pROC::auc(r)), 3), ")"),
         FPR = 1 - r$specificities, TPR = r$sensitivities)
})
p09 <- ggplot(roc_long, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(linewidth = 0.9) +
  geom_abline(linetype = "dashed", color = "grey50") +
  labs(title = "", subtitle = "", main = "", x = "False Positive Rate", y = "True Positive Rate") +
  theme_pub
save_plt(p09, "09_multi_model_roc_curves.png", w = 10.5, h = 7)

p10 <- ggplot(t10_benchmarks, aes(x = reorder(Model, ROC_AUC), y = ROC_AUC)) +
  geom_point(size = 3.5, color = "#08519c") +
  geom_errorbar(aes(ymin = AUC_95CI_Low, ymax = AUC_95CI_High), width = 0.25, color = "#08519c") +
  coord_flip() +
  labs(title = "", subtitle = "", main = "", x = NULL, y = "Test ROC-AUC (95% DeLong CI)") +
  theme_pub
save_plt(p10, "10_auc_forest_plot_with_95ci.png")

p11 <- t12_shap %>%
  slice_max(Mean_Abs_SHAP, n = 20) %>%
  ggplot(aes(x = reorder(Feature, Mean_Abs_SHAP), y = Mean_Abs_SHAP,
             fill = Mean_Signed_SHAP_Positive > 0)) +
  geom_col() +
  coord_flip() +
  scale_fill_manual(values = c("TRUE" = "#1b9e77", "FALSE" = "#d95f02"),
                    labels = c("Positive Stance Shift", "Negative Stance Shift")) +
  labs(title = "", subtitle = "", main = "", x = "Linguistic / Subword Feature",
       y = "Mean |SHAP Contribution|", fill = "Directional Effect") +
  theme_pub
save_plt(p11, "11_shap_directional_feature_importance.png", w = 10.5, h = 7)

super_cls <- factor(ifelse(preds_df$ML_DL_Super_Ens >= 0.5, "Target_Positive", "Target_Negative"),
                    levels = c("Target_Positive", "Target_Negative"))
cm_tbl <- as_tibble(table(Truth = preds_df$actual_class, Predicted = super_cls))
p12 <- ggplot(cm_tbl, aes(x = Predicted, y = Truth, fill = n)) +
  geom_tile(color = "white") +
  geom_text(aes(label = n), size = 6, fontface = "bold", color = "white") +
  scale_fill_gradient(low = "#6baed6", high = "#08519c") +
  labs(title = "", subtitle = "", main = "", x = "Predicted Class", y = "Observed Class") +
  theme_pub
save_plt(p12, "12_super_ensemble_confusion_matrix.png", w = 7.5, h = 6)

p13 <- ggplot(t13_cal, aes(x = mean_pred, y = obs_rate)) +
  geom_abline(linetype = "dashed", color = "grey50") +
  geom_line(color = "#d95f02", linewidth = 1.1) +
  geom_point(size = 3, color = "#d95f02") +
  labs(title = "", subtitle = "", main = "", x = "Mean Predicted Probability", y = "Observed Empirical Rate") +
  theme_pub
save_plt(p13, "13_calibration_reliability_curve.png")

p14 <- ggplot(preds_df, aes(x = ML_DL_Super_Ens, fill = actual_class)) +
  geom_density(alpha = 0.55) +
  labs(title = "", subtitle = "", main = "", x = "Predicted P(Target_Positive)", y = "Density", fill = "True Class") +
  theme_pub
save_plt(p14, "14_predicted_probability_separation.png")

p15 <- t14_corr %>%
  pivot_longer(-Model, names_to = "Model2", values_to = "Correlation") %>%
  ggplot(aes(x = Model, y = Model2, fill = Correlation)) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(Correlation, 2)), size = 3.2) +
  scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac", midpoint = 0.75, limits = c(0.4, 1)) +
  labs(title = "", subtitle = "", main = "", x = NULL, y = NULL) +
  theme_pub + theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_plt(p15, "15_ensemble_diversity_heatmap.png", w = 8.5, h = 7)

message("======================================================================")
message("Q1 JOURNAL PIPELINE COMPLETE!")
message("15 CSVs saved in: ", tbl_dir)
message("15 PNGs saved in: ", plt_dir)
message("======================================================================")