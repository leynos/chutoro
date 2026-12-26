//! Reads one Rust source file for unsafe Rust and its lint exceptions.
//!
//! The reading is syntactic, so it sees every `cfg` branch at once and needs no
//! target toolchain. Whatever it cannot attribute to one function, such as
//! unsafe Rust inside a macro, is reported as a problem rather than recorded.

use proc_macro2::{TokenStream, TokenTree};
use quote::ToTokens;
use syn::visit::{self, Visit};

use super::{AttributeRecord, FunctionRecord, Inventory};

/// Attributes that are unsafe to apply.
const FORBIDDEN_ATTRIBUTES: [&str; 4] = ["export_name", "link_section", "no_mangle", "unsafe"];

/// Why `include!` is refused, however it is named.
const INCLUDE: &str = "`include!` brings in source this check cannot read";

/// A module declared in one file and written in another.
pub struct ChildModule {
    /// Module names leading to it, relative to the declaring file.
    pub path: Vec<String>,
    /// Every `cfg` predicate in force at the declaration.
    pub cfg: Vec<String>,
    /// The file named by a `#[path]` attribute, beside the declaring file.
    pub file: Option<String>,
}

/// What the source files read so far contain.
#[derive(Default)]
pub struct Findings {
    /// Unsafe functions and `unsafe_code` attributes to compare with the record.
    pub inventory: Inventory,
    /// Constructs no record may permit.
    pub problems: Vec<String>,
}

/// Walks one file's syntax tree, adding to the shared findings.
struct Scanner<'a> {
    file: &'a str,
    cfg: Vec<String>,
    modules: Vec<String>,
    function: Option<FunctionRecord>,
    children: Vec<ChildModule>,
    findings: &'a mut Findings,
}

/// Read `source`, compiled under `cfg`, and return the modules it declares.
pub fn scan_file(
    file: &str,
    source: &str,
    cfg: Vec<String>,
    findings: &mut Findings,
) -> Vec<ChildModule> {
    let tree = match syn::parse_file(source) {
        Ok(tree) => tree,
        Err(error) => {
            findings
                .problems
                .push(format!("{file}: cannot be parsed: {error}"));
            return Vec::new();
        }
    };
    let mut scanner = Scanner {
        file,
        cfg,
        modules: Vec::new(),
        function: None,
        children: Vec::new(),
        findings,
    };
    scanner.visit_file(&tree);
    scanner.children
}

/// Report whether any token, at any depth, is one of `words`.
fn mentions(tokens: TokenStream, words: &[&str]) -> bool {
    tokens.into_iter().any(|tree| match tree {
        TokenTree::Ident(ident) => words.iter().any(|word| ident == word),
        TokenTree::Group(group) => mentions(group.stream(), words),
        TokenTree::Punct(_) | TokenTree::Literal(_) => false,
    })
}

/// Report whether an attribute, direct or conditional, is one no record permits.
///
/// A conditional `path` is also refused, because the walk cannot follow it.
fn is_forbidden(attribute: &syn::Attribute) -> bool {
    let tokens = attribute.meta.to_token_stream();
    if attribute.path().is_ident("cfg_attr") {
        return mentions(tokens.clone(), &FORBIDDEN_ATTRIBUTES) || mentions(tokens, &["path"]);
    }
    FORBIDDEN_ATTRIBUTES.iter().any(|word| {
        attribute
            .path()
            .segments
            .iter()
            .any(|segment| segment.ident == word)
    })
}

/// Return the file a `#[path = "..."]` attribute names.
fn path_override(attributes: &[syn::Attribute]) -> Option<String> {
    attributes
        .iter()
        .filter(|attribute| attribute.path().is_ident("path"))
        .find_map(
            |attribute| match &attribute.meta.require_name_value().ok()?.value {
                syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(file),
                    ..
                }) => Some(file.value()),
                _ => None,
            },
        )
}

/// Return the predicates of the `#[cfg(...)]` attributes in `attributes`.
fn cfg_predicates(attributes: &[syn::Attribute]) -> Vec<String> {
    attributes
        .iter()
        .filter(|attribute| attribute.path().is_ident("cfg"))
        .filter_map(|attribute| attribute.meta.require_list().ok())
        .map(|list| list.tokens.to_string())
        .collect()
}

/// Name a lint attribute: `expect` for a reasoned one, else its whole text.
fn exception_text(attribute: &syn::Attribute) -> String {
    let reasoned_expect = attribute.path().is_ident("expect")
        && attribute.meta.require_list().is_ok_and(|list| {
            let text = list.tokens.to_string();
            text.starts_with("unsafe_code , reason = ")
        });
    if reasoned_expect {
        "expect".to_owned()
    } else {
        attribute.to_token_stream().to_string()
    }
}

impl Scanner<'_> {
    fn problem(&mut self, what: &str) {
        let place = self.modules.join("::");
        self.findings
            .problems
            .push(format!("{}: {place}: {what}", self.file));
    }

    /// Record or reject one attribute, wherever it appears.
    fn read_attribute(&mut self, attribute: &syn::Attribute) {
        let tokens = attribute.meta.to_token_stream();
        if is_forbidden(attribute) {
            self.problem(&format!("forbidden attribute `{tokens}`"));
        }
        if !mentions(tokens, &["unsafe_code"]) {
            return;
        }
        if let Some(function) = self.function.as_mut() {
            function.exceptions.push(exception_text(attribute));
        } else {
            let record = AttributeRecord {
                file: self.file.to_owned(),
                item: self.modules.join("::"),
                attribute: attribute.to_token_stream().to_string(),
            };
            self.findings.inventory.attribute.push(record);
        }
    }

    /// Run `walk` with `name` and the item's `cfg` predicates in force.
    fn within(
        &mut self,
        name: String,
        attributes: &[syn::Attribute],
        walk: impl FnOnce(&mut Self),
    ) {
        let outer_cfg = self.cfg.len();
        self.cfg.extend(cfg_predicates(attributes));
        self.modules.push(name);
        walk(self);
        self.modules.pop();
        self.cfg.truncate(outer_cfg);
    }

    /// Collect the unsafe blocks and exceptions belonging to one function.
    fn read_function(
        &mut self,
        attributes: &[syn::Attribute],
        signature: &syn::Signature,
        walk: impl FnOnce(&mut Self),
    ) {
        let name = signature.ident.to_string();
        if signature.unsafety.is_some() {
            self.problem(&format!("`{name}` is an `unsafe fn`"));
        }
        let mut cfg = self.cfg.clone();
        cfg.extend(cfg_predicates(attributes));
        let mut path = self.modules.clone();
        path.push(name);
        let outer = self.function.replace(FunctionRecord {
            file: self.file.to_owned(),
            name: path.join("::"),
            cfg,
            exceptions: Vec::new(),
            operations: Vec::new(),
        });
        for attribute in attributes {
            self.read_attribute(attribute);
        }
        // Parameters carry attributes of their own.
        self.visit_signature(signature);
        walk(self);
        let finished = std::mem::replace(&mut self.function, outer);
        let relevant =
            finished.filter(|found| !found.exceptions.is_empty() || !found.operations.is_empty());
        self.findings.inventory.function.extend(relevant);
    }
}

impl<'ast> Visit<'ast> for Scanner<'_> {
    fn visit_attribute(&mut self, attribute: &'ast syn::Attribute) {
        self.read_attribute(attribute);
    }

    fn visit_item_mod(&mut self, module: &'ast syn::ItemMod) {
        let name = module.ident.to_string();
        if module.content.is_none() {
            let mut path = self.modules.clone();
            path.push(name.clone());
            let mut cfg = self.cfg.clone();
            cfg.extend(cfg_predicates(&module.attrs));
            let file = path_override(&module.attrs);
            if file.is_some() && !self.modules.is_empty() {
                self.problem("`#[path]` inside an inline module");
            }
            self.children.push(ChildModule { path, cfg, file });
        }
        self.within(name, &module.attrs, |scanner| {
            visit::visit_item_mod(scanner, module);
        });
    }

    fn visit_item_impl(&mut self, block: &'ast syn::ItemImpl) {
        if block.unsafety.is_some() {
            self.problem("`unsafe impl`");
        }
        let name = block.self_ty.to_token_stream().to_string();
        self.within(name, &block.attrs, |scanner| {
            visit::visit_item_impl(scanner, block);
        });
    }

    fn visit_item_trait(&mut self, item: &'ast syn::ItemTrait) {
        if item.unsafety.is_some() {
            self.problem("`unsafe trait`");
        }
        self.within(item.ident.to_string(), &item.attrs, |scanner| {
            visit::visit_item_trait(scanner, item);
        });
    }

    fn visit_item_foreign_mod(&mut self, _: &'ast syn::ItemForeignMod) {
        self.problem("`extern` block");
    }

    fn visit_item_fn(&mut self, function: &'ast syn::ItemFn) {
        self.read_function(&function.attrs, &function.sig, |scanner| {
            scanner.visit_block(&function.block);
        });
    }

    fn visit_impl_item_fn(&mut self, function: &'ast syn::ImplItemFn) {
        self.read_function(&function.attrs, &function.sig, |scanner| {
            scanner.visit_block(&function.block);
        });
    }

    fn visit_trait_item_fn(&mut self, function: &'ast syn::TraitItemFn) {
        self.read_function(&function.attrs, &function.sig, |scanner| {
            if let Some(body) = &function.default {
                scanner.visit_block(body);
            }
        });
    }

    fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
        if mentions(item.tree.to_token_stream(), &["include"]) {
            self.problem(INCLUDE);
        }
        visit::visit_item_use(self, item);
    }

    fn visit_expr_unsafe(&mut self, expression: &'ast syn::ExprUnsafe) {
        let body: Vec<String> = expression
            .block
            .stmts
            .iter()
            .map(|statement| statement.to_token_stream().to_string())
            .collect();
        match self.function.as_mut() {
            Some(function) => function.operations.push(body.join(" ")),
            None => self.problem("`unsafe` block outside a function"),
        }
        visit::visit_expr_unsafe(self, expression);
    }

    fn visit_macro(&mut self, invocation: &'ast syn::Macro) {
        let name = invocation.path.to_token_stream().to_string();
        let is_include = invocation
            .path
            .segments
            .last()
            .is_some_and(|segment| segment.ident == "include");
        if is_include || mentions(invocation.tokens.clone(), &["include"]) {
            self.problem(INCLUDE);
        }
        if mentions(invocation.tokens.clone(), &["unsafe", "unsafe_code"]) {
            self.problem(&format!("unsafe Rust inside `{name}!`"));
        }
    }
}
