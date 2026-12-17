use babelea::tokenizer::O200kTokenizer;
fn token_fixture() -> &'static O200kTokenizer {
    static TOK: std::sync::OnceLock<O200kTokenizer> = std::sync::OnceLock::new();
    TOK.get_or_init(O200kTokenizer::new)
}
mod ja_supersession;
mod oss_hardening;
mod overlay_bench;
mod swarm_harness;
