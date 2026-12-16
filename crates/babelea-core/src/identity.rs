//! Host-supplied identity shared by the overlay and governance ledger.
use crate::json::{obj, string, JsonVal as J};
use std::str::FromStr;

pub fn key(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Role {
    Proposer,
    Auditor,
    Verifier,
    Reporter,
}
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Actor {
    pub principal: String,
    pub family: String,
    pub role: Role,
}
impl Actor {
    pub fn anonymous() -> Self {
        Self {
            principal: "anonymous".into(),
            family: "anonymous".into(),
            role: Role::Reporter,
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        if !key(&self.principal) || !key(&self.family) {
            return Err("invalid actor".into());
        }
        Ok(())
    }
    pub fn json(&self) -> J {
        obj(vec![
            ("principal", J::Str(self.principal.clone())),
            ("family", J::Str(self.family.clone())),
            ("role", J::Str(format!("{:?}", self.role).to_lowercase())),
        ])
    }
    pub fn parse(v: &J) -> Result<Self, String> {
        format!(
            "{}:{}:{}",
            string(v, "family")?,
            string(v, "principal")?,
            string(v, "role")?
        )
        .parse()
    }
}
impl FromStr for Actor {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let mut parts = s.splitn(3, ':');
        let family = parts.next().unwrap();
        let principal = parts.next().ok_or("expected family:principal:role")?;
        let role = match parts
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "proposer" => Role::Proposer,
            "auditor" => Role::Auditor,
            "verifier" => Role::Verifier,
            "reporter" => Role::Reporter,
            _ => return Err("invalid actor role".into()),
        };
        let a = Self {
            principal: principal.into(),
            family: family.into(),
            role,
        };
        a.validate()?;
        Ok(a)
    }
}
