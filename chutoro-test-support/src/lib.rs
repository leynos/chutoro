//! Shared test utilities used across chutoro crates.

pub mod tracing {
    //! Recording layer utilities for capturing spans and events in tests.
    mod field_recorder;

    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, MutexGuard};

    use tracing::subscriber::NoSubscriber;
    use tracing::{Dispatch, Event, Level, Subscriber};
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::Context;
    use tracing_subscriber::registry::LookupSpan;

    use self::field_recorder::FieldRecorder;

    /// Keeps a callsite's cached interest from being fixed at `never` by a
    /// first touch from a thread with no recording subscriber installed.
    ///
    /// `tracing-core` caches the [`Interest`] of every callsite the first time
    /// that callsite is recorded. While only one [`Dispatch`] is registered,
    /// `tracing-core` 0.1.36 rebuilds that interest through
    /// `Rebuilder::JustOne`, which asks only the current thread's default
    /// dispatcher. A test that records nothing can therefore cache
    /// [`Interest::never`] for a callsite before a capture test's
    /// `with_default` scope reaches it, because its thread has no default
    /// dispatcher to ask.
    ///
    /// This guard registers a second, inert [`Dispatch`] built from
    /// [`NoSubscriber`]. With two live dispatches, `tracing-core` rebuilds
    /// callsite interest from every registered dispatcher, and the inert
    /// dispatcher's `never` combines with the recording subscriber's `always`
    /// as [`Interest::sometimes`] rather than `never`. The recording
    /// subscriber is then asked on the thread that actually records.
    ///
    /// The pin records nothing and installs no subscriber. Create it before the
    /// recording subscriber, and keep it alive until `with_default` returns and
    /// every snapshot has been taken.
    ///
    /// ## Residual upstream race
    ///
    /// `DefaultCallsite::register` reads the registry's `has_just_one` flag
    /// before it computes interest, and stores the computed interest
    /// unconditionally afterwards. A registration that straddles a
    /// `Dispatch::new` can therefore store `never` after the rebuild that would
    /// have corrected it, even with several dispatches live. No sequence of
    /// downstream dispatches closes that window; it needs a fix in
    /// `tracing-core` itself. Create the pin immediately before the recording
    /// subscriber so the unprotected interval is limited to dispatch setup,
    /// rather than the whole time a capture test is running.
    ///
    /// [`Dispatch`]: tracing::Dispatch
    /// [`Interest`]: tracing::subscriber::Interest
    /// [`Interest::never`]: tracing::subscriber::Interest::never
    /// [`Interest::sometimes`]: tracing::subscriber::Interest::sometimes
    /// [`NoSubscriber`]: tracing::subscriber::NoSubscriber
    #[must_use = "callsite interest is only pinned while the guard is alive"]
    pub struct CallsiteInterestPin {
        /// Inert dispatcher whose sole purpose is to keep the callsite registry
        /// holding more than one live dispatch.
        _inert: Dispatch,
    }

    /// Registers an inert dispatcher that keeps callsite interest from being
    /// cached as [`Interest::never`] by an unscoped first touch.
    ///
    /// See [`CallsiteInterestPin`] for the mechanism and the lifetime rule.
    ///
    /// [`Interest::never`]: tracing::subscriber::Interest::never
    ///
    /// # Returns
    ///
    /// A [`CallsiteInterestPin`] that keeps its inert dispatcher registered for
    /// as long as the value is alive. Dropping it releases the guard's strong
    /// reference to that dispatcher: the dispatcher registry holds weak
    /// references and removes dead entries during a later dispatch
    /// registration, and a concurrent upgrade can keep the dispatch alive a
    /// little longer. Any other live pin keeps its own dispatcher alive. Bind
    /// the guard to a named local that outlives the capture and every snapshot
    /// taken from it.
    ///
    /// # Examples
    /// ```
    /// use chutoro_test_support::tracing::{RecordingLayer, pin_callsite_interest};
    /// use tracing_subscriber::layer::SubscriberExt;
    ///
    /// let _pin = pin_callsite_interest();
    /// let layer = RecordingLayer::default();
    /// let subscriber = tracing_subscriber::registry().with(layer.clone());
    ///
    /// tracing::subscriber::with_default(subscriber, || {
    ///     tracing::info_span!("example_span").in_scope(|| {});
    /// });
    ///
    /// assert_eq!(
    ///     layer.spans().first().map(|span| span.name.as_str()),
    ///     Some("example_span"),
    /// );
    /// ```
    #[must_use = "callsite interest is only pinned while the guard is alive"]
    pub fn pin_callsite_interest() -> CallsiteInterestPin {
        CallsiteInterestPin {
            _inert: Dispatch::new(NoSubscriber::new()),
        }
    }

    /// Recording layer installed during tests to capture spans and events for
    /// later assertions. The layer records structured metadata so integration
    /// and behavioural tests can verify instrumentation deterministically.
    #[derive(Clone, Default)]
    pub struct RecordingLayer {
        /// Closed spans captured in completion order.
        spans: Arc<Mutex<Vec<SpanRecord>>>,
        /// Events captured in emission order.
        events: Arc<Mutex<Vec<EventRecord>>>,
    }

    impl RecordingLayer {
        /// Returns a snapshot of the closed spans recorded by the layer in
        /// completion order so instrumentation can be asserted without holding
        /// the internal lock.
        ///
        /// A poisoned span store is recovered, and its recovery is recorded in
        /// the event store after the span guard is released.
        ///
        /// # Examples
        /// ```
        /// use chutoro_test_support::tracing::RecordingLayer;
        ///
        /// let layer = RecordingLayer::default();
        /// assert!(layer.spans().is_empty());
        /// ```
        #[must_use]
        pub fn spans(&self) -> Vec<SpanRecord> {
            let (guard, recovered) = lock_store(&self.spans);
            let snapshot = guard.clone();
            drop(guard);
            if recovered {
                self.record_recovery("test_support.recording_layer.spans", "spans");
            }
            snapshot
        }

        /// Returns a snapshot of the emitted events recorded by the layer in
        /// emission order for verifying structured diagnostics in tests.
        ///
        /// A poisoned event store is recovered, and the snapshot includes the
        /// synthetic recovery record for that acquisition.
        ///
        /// # Examples
        /// ```
        /// use chutoro_test_support::tracing::RecordingLayer;
        ///
        /// let layer = RecordingLayer::default();
        /// assert!(layer.events().is_empty());
        /// ```
        #[must_use]
        pub fn events(&self) -> Vec<EventRecord> {
            let (mut guard, recovered) = lock_store(&self.events);
            if recovered {
                guard.push(recovery_event(
                    "test_support.recording_layer.events",
                    "events",
                ));
            }
            guard.clone()
        }

        /// Record a deferred recovery warning in the event store.
        ///
        /// The store is re-acquired after the caller has released any other
        /// recording guard. If that store is itself poisoned, its own recovery
        /// is recorded first. `operation` names the accessor or callback that
        /// recovered the outer store.
        fn record_recovery(&self, resource: &'static str, operation: &'static str) {
            let (mut events, recovered) = lock_store(&self.events);
            if recovered {
                events.push(recovery_event(
                    "test_support.recording_layer.events",
                    "events",
                ));
            }
            events.push(recovery_event(resource, operation));
        }
    }

    /// Acquire a recording store, recovering from poisoning.
    ///
    /// The returned flag records whether the guard came from a poisoned lock.
    /// Callers release the guard before recording the recovery, because a
    /// tracing event dispatched from inside a layer callback is suppressed;
    /// recording a synthetic event directly in the buffer keeps the warning
    /// observable even in the snapshot that the caller returns.
    fn lock_store<T>(store: &Mutex<Vec<T>>) -> (MutexGuard<'_, Vec<T>>, bool) {
        match store.lock() {
            Ok(guard) => (guard, false),
            Err(poisoned) => (poisoned.into_inner(), true),
        }
    }

    /// Build the synthetic event recorded when a store recovers from poison.
    fn recovery_event(resource: &'static str, operation: &'static str) -> EventRecord {
        let mut fields = HashMap::new();
        fields.insert("resource".to_owned(), resource.to_owned());
        fields.insert("operation".to_owned(), operation.to_owned());
        fields.insert(
            "message".to_owned(),
            "recovered from a poisoned lock".to_owned(),
        );
        EventRecord {
            level: Level::WARN,
            target: "chutoro::poison_recovery".to_owned(),
            fields,
        }
    }

    /// Snapshot of a closed span, including its name and recorded fields, used
    /// by tests to assert span metadata and field values.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SpanRecord {
        /// Span name captured from the tracing metadata.
        pub name: String,
        /// Structured fields recorded against the span.
        pub fields: HashMap<String, String>,
    }

    /// Snapshot of an emitted tracing event, capturing its level, target, and
    /// structured fields so tests can assert diagnostic payloads precisely.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct EventRecord {
        /// Log level associated with the recorded event.
        pub level: Level,
        /// Event target string extracted from the metadata.
        pub target: String,
        /// Structured fields attached to the event.
        pub fields: HashMap<String, String>,
    }

    /// Mutable span data accumulated before the span closes.
    #[derive(Default)]
    struct SpanData {
        /// Name read from the tracing metadata.
        name: String,
        /// Structured values recorded against the span.
        fields: HashMap<String, String>,
    }

    impl<S> Layer<S> for RecordingLayer
    where
        S: Subscriber + for<'span> LookupSpan<'span>,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            id: &tracing::span::Id,
            ctx: Context<'_, S>,
        ) {
            if let Some(span) = ctx.span(id) {
                let mut data = SpanData {
                    name: attrs.metadata().name().to_owned(),
                    fields: HashMap::new(),
                };
                attrs.record(&mut FieldRecorder::new(&mut data.fields));
                span.extensions_mut().insert(data);
            }
        }

        fn on_record(
            &self,
            id: &tracing::span::Id,
            values: &tracing::span::Record<'_>,
            ctx: Context<'_, S>,
        ) {
            let Some(span) = ctx.span(id) else {
                return;
            };
            let mut extensions = span.extensions_mut();
            let Some(data) = extensions.get_mut::<SpanData>() else {
                return;
            };
            values.record(&mut FieldRecorder::new(&mut data.fields));
        }

        fn on_close(&self, id: tracing::span::Id, ctx: Context<'_, S>) {
            let Some(span) = ctx.span(&id) else {
                return;
            };
            let Some(data) = span.extensions_mut().remove::<SpanData>() else {
                return;
            };
            let (mut spans, recovered) = lock_store(&self.spans);
            spans.push(SpanRecord {
                name: data.name,
                fields: data.fields,
            });
            drop(spans);
            if recovered {
                self.record_recovery("test_support.recording_layer.spans", "on_close");
            }
        }

        fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
            let mut fields = HashMap::new();
            event.record(&mut FieldRecorder::new(&mut fields));
            let (mut events, recovered) = lock_store(&self.events);
            if recovered {
                events.push(recovery_event(
                    "test_support.recording_layer.events",
                    "on_event",
                ));
            }
            events.push(EventRecord {
                level: *event.metadata().level(),
                target: event.metadata().target().to_owned(),
                fields,
            });
        }
    }

    #[cfg(test)]
    mod tests;
}

pub mod ci;
