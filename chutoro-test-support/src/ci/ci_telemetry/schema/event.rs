//! The event and runner-selection arm closed vocabulary.

use serde::{Deserialize, Serialize};

/// The event that started a workflow run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Event {
    /// A pull request event.
    #[serde(rename = "pull_request")]
    PullRequest,
    /// A push to a branch.
    #[serde(rename = "push")]
    Push,
    /// A scheduled run.
    #[serde(rename = "schedule")]
    Schedule,
    /// A manually dispatched run.
    #[serde(rename = "workflow_dispatch")]
    WorkflowDispatch,
}

impl Event {
    /// Return the stable record spelling of this event.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PullRequest => "pull_request",
            Self::Push => "push",
            Self::Schedule => "schedule",
            Self::WorkflowDispatch => "workflow_dispatch",
        }
    }

    /// Parse the stable record spelling of an event.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "pull_request" => Some(Self::PullRequest),
            "push" => Some(Self::Push),
            "schedule" => Some(Self::Schedule),
            "workflow_dispatch" => Some(Self::WorkflowDispatch),
            _ => None,
        }
    }
}

/// The runner-selection arm a lane actually took.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EventArm {
    /// A pull request that selected the paid runner.
    #[serde(rename = "pull-request")]
    PullRequest,
    /// A fork's pull request that fell back to GitHub hosting.
    #[serde(rename = "fork-fallback")]
    ForkFallback,
    /// A Dependabot pull request that fell back to GitHub hosting.
    #[serde(rename = "dependabot-fallback")]
    DependabotFallback,
    /// A scheduled run that stayed on GitHub hosting.
    #[serde(rename = "scheduled")]
    Scheduled,
    /// A push run, which is on the feedback path in this repository.
    #[serde(rename = "push")]
    Push,
    /// A manually dispatched run.
    #[serde(rename = "dispatch")]
    Dispatch,
}

impl EventArm {
    /// Return the stable record spelling of this arm.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PullRequest => "pull-request",
            Self::ForkFallback => "fork-fallback",
            Self::DependabotFallback => "dependabot-fallback",
            Self::Scheduled => "scheduled",
            Self::Push => "push",
            Self::Dispatch => "dispatch",
        }
    }

    /// Parse the stable record spelling of an arm.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "pull-request" => Some(Self::PullRequest),
            "fork-fallback" => Some(Self::ForkFallback),
            "dependabot-fallback" => Some(Self::DependabotFallback),
            "scheduled" => Some(Self::Scheduled),
            "push" => Some(Self::Push),
            "dispatch" => Some(Self::Dispatch),
            _ => None,
        }
    }

    /// Report whether this arm belongs to `event`.
    #[must_use]
    pub const fn matches_event(self, event: Event) -> bool {
        match event {
            Event::PullRequest => matches!(
                self,
                Self::PullRequest | Self::ForkFallback | Self::DependabotFallback
            ),
            Event::Push => matches!(self, Self::Push),
            Event::Schedule => matches!(self, Self::Scheduled),
            Event::WorkflowDispatch => matches!(self, Self::Dispatch),
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the event and arm vocabulary.

    use super::*;

    #[test]
    fn every_event_round_trips_through_its_spelling() {
        for event in [
            Event::PullRequest,
            Event::Push,
            Event::Schedule,
            Event::WorkflowDispatch,
        ] {
            assert_eq!(Event::parse(event.as_str()), Some(event));
        }
    }

    #[test]
    fn every_arm_round_trips_through_its_spelling() {
        for arm in [
            EventArm::PullRequest,
            EventArm::ForkFallback,
            EventArm::DependabotFallback,
            EventArm::Scheduled,
            EventArm::Push,
            EventArm::Dispatch,
        ] {
            assert_eq!(EventArm::parse(arm.as_str()), Some(arm));
        }
    }

    #[test]
    fn arms_match_only_their_own_event() {
        assert!(EventArm::ForkFallback.matches_event(Event::PullRequest));
        assert!(EventArm::Scheduled.matches_event(Event::Schedule));
        assert!(!EventArm::Scheduled.matches_event(Event::PullRequest));
        assert!(!EventArm::PullRequest.matches_event(Event::Push));
    }
}
