Feature: Count-triggered session refresh
  A session configured with a refresh threshold refreshes itself from append.

  Scenario: Reaching the threshold publishes a snapshot
    Given a session over 8 points that refreshes every 4 points
    When the caller appends points 0 to 2
    Then the snapshot version is 0
    When the caller appends point 3
    Then the snapshot version is 1
    And the labels cover 4 points

  Scenario: One large batch causes one refresh
    Given a session over 12 points that refreshes every 4 points
    When the caller appends points 0 to 8
    Then the snapshot version is 1
    And the labels cover 9 points

  Scenario: The manual policy never refreshes from append
    Given a session over 8 points with the manual refresh policy
    When the caller appends points 0 to 7
    Then the snapshot version is 0

  Scenario: An explicit refresh restarts the count
    Given a session over 8 points that refreshes every 4 points
    When the caller appends points 0 to 2
    And the caller refreshes the session
    And the caller appends points 3 to 5
    Then the snapshot version is 1
    And the labels cover 3 points

  Scenario: A failed automatic refresh keeps the points and is retried
    Given a session over 8 points that refreshes every 3 points
    When the caller appends points 0, 1 and 3
    Then the append fails with the invalid node id code
    And the session holds 3 points
    And the snapshot version is 0
    When the caller appends point 2
    Then the snapshot version is 1
    And the labels cover 4 points
