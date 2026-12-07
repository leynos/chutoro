//! The runner billing class and environment closed vocabulary.

use serde::{Deserialize, Serialize};

/// The billing class of the runner a lane selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunnerClass {
    /// A paid Ubicloud runner.
    #[serde(rename = "paid")]
    Paid,
    /// A GitHub-hosted runner.
    #[serde(rename = "hosted")]
    Hosted,
}

impl RunnerClass {
    /// Return the stable record spelling of this class.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Paid => "paid",
            Self::Hosted => "hosted",
        }
    }

    /// Parse the stable record spelling of a class.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "paid" => Some(Self::Paid),
            "hosted" => Some(Self::Hosted),
            _ => None,
        }
    }
}

/// The runner environment GitHub reports for the assigned runner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunnerEnvironment {
    /// A self-hosted runner, which is Ubicloud in this repository.
    #[serde(rename = "self-hosted")]
    SelfHosted,
    /// A runner from GitHub's hosted pool.
    #[serde(rename = "github-hosted")]
    GitHubHosted,
}

impl RunnerEnvironment {
    /// Return the stable record spelling of this environment.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SelfHosted => "self-hosted",
            Self::GitHubHosted => "github-hosted",
        }
    }

    /// Parse the stable record spelling of an environment.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "self-hosted" => Some(Self::SelfHosted),
            "github-hosted" => Some(Self::GitHubHosted),
            _ => None,
        }
    }

    /// Return the billing class this environment implies.
    ///
    /// Every self-hosted runner in this repository is the paid Ubicloud
    /// fleet, and GitHub's hosted Linux minutes are free on a public
    /// repository. The mapping is therefore exact for this estate; a second
    /// self-hosted pool would need a new environment value, not a silent
    /// reinterpretation of this one.
    #[must_use]
    pub const fn runner_class(self) -> RunnerClass {
        match self {
            Self::SelfHosted => RunnerClass::Paid,
            Self::GitHubHosted => RunnerClass::Hosted,
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the runner vocabulary.

    use super::*;

    #[test]
    fn self_hosted_is_the_paid_class() {
        assert_eq!(
            RunnerEnvironment::SelfHosted.runner_class(),
            RunnerClass::Paid
        );
        assert_eq!(
            RunnerEnvironment::GitHubHosted.runner_class(),
            RunnerClass::Hosted
        );
    }
}
