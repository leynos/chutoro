Feature: Reading clustering session snapshots
  Scenario: A reader created before any refresh sees the empty snapshot
    Given a clustering session over 4 points with min cluster size 2
    When I create a snapshot reader
    Then the reader sees version 0 with 0 labels

  Scenario: A reader observes a refresh published after it was created
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1,2,3"
    And I refresh the session
    Then the reader sees version 1 with 4 labels
    And the reader and the session return the same labels

  Scenario: A reader created after a refresh sees the latest snapshot
    Given a clustering session over 4 points with min cluster size 2
    When I append source indices "0,1,2,3"
    And I refresh the session
    And I create a snapshot reader
    Then the reader sees version 1 with 4 labels

  Scenario: Refreshing an empty session publishes an empty snapshot
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I refresh the session
    Then the reader sees version 1 with 0 labels

  Scenario: Appending without refreshing does not change the snapshot
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1"
    And I refresh the session
    And I append source indices "2,3"
    Then the session contains 4 points
    And the reader sees version 1 with 2 labels

  Scenario: A held snapshot is unchanged by a later refresh
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1,2,3"
    And I refresh the session
    And the reader holds its current snapshot
    And I refresh the session
    Then the held snapshot has version 1 with 4 labels
    And the reader sees version 2 with 4 labels

  Scenario: Cloned and independent readers see the same publication
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I clone the snapshot reader
    And I create a second snapshot reader
    And I append source indices "0,1,2,3"
    And I refresh the session
    Then all readers see version 1 with 4 labels

  Scenario: A reader on another thread sees the published snapshot
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1,2,3"
    And I refresh the session
    And another thread reads the snapshot
    Then the thread saw version 1 with 4 labels

  Scenario: A failed refresh leaves the reader's snapshot unchanged
    Given a clustering session over a failable source
    And a snapshot reader for the session
    When I append source indices "0,1"
    And I refresh the session
    And I append source indices "2"
    And the source starts failing
    And I refresh the session
    Then the refresh is rejected
    And the reader sees version 1 with 2 labels

  Scenario: A reader outlives its session
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1,2,3"
    And I refresh the session
    And I drop the session
    Then the reader sees version 1 with 4 labels