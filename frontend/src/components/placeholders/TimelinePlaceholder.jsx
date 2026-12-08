export default function TimelinePlaceholder({ events, markers = [] }) {
  return (
    <div>
      {markers.length === 0 && events.length === 0 && (
        <p>No events or question markers found.</p>
      )}
      <ul className="plain-list">
        {markers.map((marker) => (
          <li key={marker.markerId}>
            Question marker at {marker.timestamp}s: {marker.description}
          </li>
        ))}
        {events.map((event) => (
          <li key={event.event_id ?? event.eventId}>
            {event.source}: {event.user_facing_label ?? event.displayLabel},{" "}
            {event.review_start_time ?? event.timestampStart}s to{" "}
            {event.review_end_time ?? event.timestampEnd}s
          </li>
        ))}
      </ul>
    </div>
  );
}
