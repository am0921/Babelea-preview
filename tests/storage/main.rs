use babelea::tokenizer::O200kTokenizer;
fn token_fixture() -> &'static O200kTokenizer {
    static TOK: std::sync::OnceLock<O200kTokenizer> = std::sync::OnceLock::new();
    TOK.get_or_init(O200kTokenizer::new)
}
mod biba_and_html;
mod bpack;
mod epistemic;
mod span_scope;
